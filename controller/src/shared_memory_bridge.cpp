#include "cr35/controller/shared_memory_bridge.hpp"
#include <windows.h>
#include <array>
#include <cstring>
#include <memory>
#include <string>

namespace cr35::controller {
namespace {
constexpr std::array<int, 3> sizes{sizeof(ActionFrame), sizeof(RobotFrame), sizeof(HumanFrame)};
constexpr std::array<const char *, 3> names{"DSAC_ACTION", "ROBOT_STATE", "HUMAN_STATE"};
constexpr LONG64 signature = 0x4352333500010000LL;  // CR35, protocol 1
struct Mapping {
  HANDLE file = nullptr;
  HANDLE writer_lease = nullptr;
  volatile LONG64 *words = nullptr;
  int bytes = 0;
  std::uint64_t sequence = 0;
  ~Mapping() {
    if (words) UnmapViewOfFile(const_cast<LONG64 *>(words));
    if (file) CloseHandle(file);
    if (writer_lease) CloseHandle(writer_lease);
  }
};
LONG64 load(volatile LONG64 *p) noexcept {
  return InterlockedCompareExchange64(p, 0, 0);
}
}  // namespace

std::uint64_t cr35_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

void *cr35_open(const char *session, int channel, int create, int writer) noexcept {
  try {
    if (!session || channel < 0 || channel >= 3) return nullptr;
    const std::string id(session);
    if (id.empty() || id.size() > 64 ||
        id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
            std::string::npos) return nullptr;
    const std::string name = "Local\\CR35_" + id + "_" + names[channel];
    auto map = std::make_unique<Mapping>();
    map->bytes = sizes[channel];
    const DWORD length = map->bytes + 16;
    if (writer) {
      map->writer_lease = CreateMutexA(nullptr, FALSE, (name + "_writer").c_str());
      if (!map->writer_lease || GetLastError() == ERROR_ALREADY_EXISTS) return nullptr;
    }
    if (create) {
      map->file = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, length,
                                     name.c_str());
      if (!map->file || GetLastError() == ERROR_ALREADY_EXISTS) return nullptr;
    } else {
      map->file = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, name.c_str());
      if (!map->file) return nullptr;
    }
    map->words = static_cast<volatile LONG64 *>(MapViewOfFile(map->file, FILE_MAP_ALL_ACCESS,
                                                              0, 0, length));
    if (!map->words) return nullptr;
    const auto header = signature + map->bytes;
    if (create) InterlockedExchange64(map->words, header);
    if (load(map->words) != header) return nullptr;
    if (writer) {
      if (load(map->words + 1) & 1) return nullptr;  // interrupted publication, start a new session
      map->sequence = load(map->words + 2);
    }
    return map.release();
  } catch (...) {
    return nullptr;
  }
}

void cr35_close(void *handle) noexcept { delete static_cast<Mapping *>(handle); }

int cr35_write(void *handle, const void *data, int size) noexcept {
  auto map = static_cast<Mapping *>(handle);
  if (!map || !map->writer_lease || !data || map->bytes != size) return -1;
  const auto bytes = static_cast<const unsigned char *>(data);
  std::uint64_t seq;
  std::memcpy(&seq, data, sizeof(seq));
  if (seq <= map->sequence) return -2;
  auto words = map->words;
  InterlockedIncrement64(words + 1);
  for (int i = 0; i < size / 8; ++i) {
    LONG64 value;
    std::memcpy(&value, bytes + i * 8, 8);
    InterlockedExchange64(words + 2 + i, value);
  }
  InterlockedIncrement64(words + 1);
  map->sequence = seq;
  return 1;
}

int cr35_read(void *handle, void *data, int size) noexcept {
  auto map = static_cast<Mapping *>(handle);
  if (!map || !data || map->bytes != size) return -1;
  auto words = map->words;
  const auto version = load(words + 1);
  if (!version || (version & 1)) return 0;
  std::array<LONG64, sizeof(HumanFrame)/8> copy;
  for (int i = 0; i < size / 8; ++i) copy[i] = load(words + 2 + i);
  if (load(words + 1) != version) return 0;
  std::memcpy(data, copy.data(), size);
  return 1;
}
}  // namespace cr35::controller
