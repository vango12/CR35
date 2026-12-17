// New protocol, version 2. Kept separate from the archived three-channel v1 ABI.
#include "cr35_next/safe_mailbox.hpp"
#include <windows.h>
#include <array>
#include <cstring>
#include <cmath>
#include <memory>
#include <string>

namespace cr35::next {
namespace {
constexpr std::uint64_t signature=0x435233354E585032ULL;
constexpr int bytes=sizeof(SafeFrame);
static_assert(bytes%8==0);
struct Map {
  HANDLE mapping{},writer{};
  volatile LONG64 *words{};
  std::uint64_t sequence{};
  ~Map(){
    if(words)UnmapViewOfFile(const_cast<LONG64*>(words));
    if(mapping)CloseHandle(mapping);
    if(writer)CloseHandle(writer);
  }
};
LONG64 load(volatile LONG64* p)noexcept{return InterlockedCompareExchange64(p,0,0);}
}
extern "C" {
__declspec(dllexport) void* next_safe_open(const char* session,int create,int writer)noexcept{
  try{
    if(!session)return nullptr;
    std::string id(session);
    if(id.empty()||id.size()>64||id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos)return nullptr;
    const std::string name="Local\\CR35NEXT_"+id+"_PLANv2";
    auto m=std::make_unique<Map>();
    if(writer){
      m->writer=CreateMutexA(nullptr,FALSE,(name+"_writer").c_str());
      if(!m->writer||GetLastError()==ERROR_ALREADY_EXISTS)return nullptr;
    }
    const DWORD size=32+bytes;
    if(create){
      m->mapping=CreateFileMappingA(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,size,name.c_str());
      if(!m->mapping||GetLastError()==ERROR_ALREADY_EXISTS)return nullptr;
    }else{
      m->mapping=OpenFileMappingA(FILE_MAP_ALL_ACCESS,FALSE,name.c_str());
      if(!m->mapping)return nullptr;
    }
    m->words=static_cast<volatile LONG64*>(MapViewOfFile(m->mapping,FILE_MAP_ALL_ACCESS,0,0,size));
    if(!m->words)return nullptr;
    LONG64 header=static_cast<LONG64>(signature+bytes);
    if(create)InterlockedExchange64(m->words,header);
    if(load(m->words)!=header)return nullptr;
    if(writer){if(load(m->words+1)&1)return nullptr;m->sequence=load(m->words+2);}
    return m.release();
  }catch(...){return nullptr;}
}
__declspec(dllexport) void next_safe_close(void* p)noexcept{delete static_cast<Map*>(p);}
__declspec(dllexport) int next_safe_publish(void* handle,const SafeFrame* frame)noexcept{
  auto* m=static_cast<Map*>(handle);
  if(!m||!m->writer||!frame||!frame->plan_seq||frame->plan_seq<=m->sequence||
     frame->count>safe_window||frame->backup_count>horizon||frame->verdict>1||
     (frame->verdict&&frame->count!=safe_window))return -1;
  if(frame->expires_ns<=frame->issued_ns||frame->approved_ns<frame->issued_ns||
     frame->feedback_seq==0||frame->action_seq==0||
     (frame->verdict&&frame->human_seq==0)||
     frame->backup_count==0)return -1;
  for(int j=0;j<18;++j)if(!std::isfinite(frame->start[j]))return -1;
  for(std::uint64_t i=0;i<frame->count*24;++i)if(!std::isfinite(frame->block[i]))return -1;
  for(std::uint64_t i=0;i<frame->backup_count*24;++i)if(!std::isfinite(frame->backup[i]))return -1;
  if(WaitForSingleObject(m->writer,10)!=WAIT_OBJECT_0)return -2;
  InterlockedIncrement64(m->words+1);
  std::memcpy(const_cast<LONG64*>(m->words+4),frame,bytes);
  InterlockedExchange64(m->words+2,static_cast<LONG64>(frame->plan_seq));
  InterlockedIncrement64(m->words+1);
  m->sequence=frame->plan_seq;
  ReleaseMutex(m->writer);
  return 1;
}
__declspec(dllexport) int next_safe_read(void* handle,std::uint64_t after,SafeFrame* frame)noexcept{
  auto* m=static_cast<Map*>(handle);
  if(!m||!frame)return -1;
  LONG64 version=load(m->words+1);
  if(!version||(version&1))return 0;
  const auto published=static_cast<std::uint64_t>(load(m->words+2));
  if(published<=after)return 0;
  const auto* src=reinterpret_cast<const std::uint8_t*>(const_cast<const LONG64*>(m->words+4));
  std::memcpy(frame,src,bytes);
  return load(m->words+1)==version&&static_cast<std::uint64_t>(load(m->words+2))==published?1:0;
}
__declspec(dllexport) int next_safe_peek(void* handle,std::uint64_t after,
                                  std::uint64_t* sequence)noexcept{
  auto* m=static_cast<Map*>(handle);
  if(!m||!sequence)return -1;
  const LONG64 version=load(m->words+1);
  if(!version||(version&1))return 0;
  const auto seq=static_cast<std::uint64_t>(load(m->words+2));
  if(seq<=after||load(m->words+1)!=version)return 0;
  *sequence=seq;return 1;
}
}
}

