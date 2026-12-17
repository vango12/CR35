#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>
#include "cr35/controller/latest_command_mailbox.hpp"
#include "cr35/controller/latest_state_mailbox.hpp"
#include "cr35/controller/safety_supervisor.hpp"

using namespace cr35::controller;
using namespace std::chrono_literals;
namespace {
void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
Joints fill(double x) { Joints a{}; a.fill(x); return a; }
StateSnapshot state(std::uint64_t seq, Clock::time_point t, double q=.4) {
  return {seq,t,fill(q),fill(0),fill(0),true};
}
struct Stats { double min{},p50{},p95{},p99{},max{}; };
Stats stats(std::vector<double> v) {
  if(v.empty()) return {};
  std::sort(v.begin(),v.end());
  auto at=[&](double p){return v[std::min(v.size()-1,std::size_t(std::ceil(p*(v.size()-1))))];};
  return {v.front(),at(.50),at(.95),at(.99),v.back()};
}
}
int main(int argc,char**argv) try {
  const auto out=argc>1?argv[1]:"async_pipeline_metrics.json";
  std::vector<double> state_gaps,control_gaps,callback_gaps,command_ages;
  // 2. Receiver simulation: 10 ms stream, jitter, invalid frame, pause, local sequence.
  LatestStateMailbox sm; std::atomic_bool done{false}; std::atomic<int> invalid_count{0};
  std::atomic<std::uint64_t> state_published{0};
  std::thread receiver([&]{
    auto deadline=Clock::now();
    for(std::uint64_t i=1;i<=65;++i){
      deadline+=10ms+(i%3==0?1ms:0ms)+(i==21?60ms:0ms);
      while(Clock::now()<deadline)std::this_thread::yield();
      auto s=state(i,Clock::now()); if(i==8){s.valid=false;++invalid_count;}
      sm.publish(s);
      ++state_published;
      if(i==8)deadline+=20ms;
    }
    done=true;
  });
  StateSnapshot s{},prev{}; std::uint64_t last=0; bool state_stale=false,invalid_seen=false; std::uint64_t repeated_reads=0;
  while(!done.load()){
    if(sm.read(s)){
      if(s.sequence==last) ++repeated_reads;
      else {
        if(last) state_gaps.push_back(std::chrono::duration<double,std::milli>(s.received_at-prev.received_at).count());
        require(s.sequence>last,"state sequence did not increase"); last=s.sequence;prev=s;
        if(!s.valid)invalid_seen=true;
      }
    }
    if(last && Clock::now()-prev.received_at>50ms)state_stale=true;
    auto next=Clock::now()+1ms;while(Clock::now()<next)std::this_thread::yield();
  }
  receiver.join(); if(sm.read(s)&&s.sequence>last){
    if(last)state_gaps.push_back(std::chrono::duration<double,std::milli>(s.received_at-prev.received_at).count());
    last=s.sequence;prev=s; if(!s.valid)invalid_seen=true;
  }
  require(state_published==65&&last==65&&repeated_reads>0,"state sequence or repeated-frame detection missing");
  require(invalid_count==1&&invalid_seen,"invalid state injection not observed");

  // 3. 1 ms trajectory advancement, refreshing feedback every ten ticks.
  SafetySupervisor guard({{fill(-3),fill(3)},fill(.01),fill(.02),150ms,50ms});
  RuckigJointTrajectory traj({fill(.2),fill(.5),fill(5)}); JointControlCycle cycle(guard,traj);
  auto t=Clock::now(); JointState fb{t,fill(.4),fill(0),true,1};
  JointTarget goal{1,t,fill(.401)}; RuckigSample last_sample{}; int samples=0; double max_dq=0,max_da=0,max_dj=0;
  LatestCommandMailbox trajectory_commands; std::uint64_t trajectory_command_count=0;
  auto wall_next=Clock::now(); auto wall_last=wall_next;
  for(int k=0;k<100;++k){
    wall_next+=1ms;
    if(k&&k%10==0){fb.sequence++;fb.received_at=t+k*1ms;fb.position_rad=last_sample.position_rad;fb.velocity_rad_s=last_sample.velocity_rad_s;}
    const auto control_begin=Clock::now();
    auto r=cycle.tick(fb,&goal,t+(k+1)*1ms);
    if(k)control_gaps.push_back(std::chrono::duration<double,std::milli>(control_begin-wall_last).count());
    wall_last=control_begin;
    require(r.phase!=Phase::fault,"trajectory async simulation faulted");
    if(k){for(int j=0;j<6;++j){max_dq=std::max(max_dq,std::abs(r.sample.position_rad[j]-last_sample.position_rad[j]));max_da=std::max(max_da,std::abs(r.sample.velocity_rad_s[j]-last_sample.velocity_rad_s[j]));max_dj=std::max(max_dj,std::abs(r.sample.acceleration_rad_s2[j]-last_sample.acceleration_rad_s2[j]));}}
    last_sample=r.sample;samples++;
    trajectory_commands.publish({static_cast<std::uint64_t>(k+1),t+(k+1)*1ms,r.sample.position_rad,false,true});
    CommandSnapshot trajectory_snapshot{};require(trajectory_commands.read(trajectory_snapshot)&&trajectory_snapshot.sequence==static_cast<std::uint64_t>(k+1),"trajectory command snapshot missing");trajectory_command_count++;
    while(Clock::now()<wall_next)std::this_thread::yield();
  }
  require(samples==100,"did not advance 100 1ms samples");

  // 4 + 6. Producer/consumer stress, coherent snapshots, stale producer interval.
  LatestCommandMailbox cm; std::atomic_bool producer_done{false}; std::atomic<std::uint64_t> writes{0};
  const auto stress_start=Clock::now();
  std::thread producer([&]{auto deadline=Clock::now();for(std::uint64_t i=1;i<=3000;++i){if(i==1000){std::this_thread::sleep_for(75ms);deadline=Clock::now();}deadline+=1ms;while(Clock::now()<deadline)std::this_thread::yield();auto q=fill(double(i));cm.publish({i,Clock::now(),q,false,true});writes=i;}producer_done=true;});
  CommandSnapshot c{}; auto last_cb=Clock::now(); std::uint64_t last_seq=0; bool coherent=true, stale_seen=false,finished_on_timeout=false; std::uint64_t reads=0;
  auto cb_next=Clock::now();
  while(!producer_done.load()){
    const auto now=Clock::now(); callback_gaps.push_back(std::chrono::duration<double,std::milli>(now-last_cb).count());last_cb=now;
    if(cm.read(c)){
      if(c.sequence){for(double x:c.position_rad)if(x!=double(c.sequence))coherent=false;
       if(c.sequence<last_seq)coherent=false;last_seq=c.sequence;
       const auto read_now=Clock::now();
       command_ages.push_back(std::chrono::duration<double,std::milli>(read_now-c.published_at).count());
       if(read_now-c.published_at>50ms){stale_seen=true;finished_on_timeout=true;}reads++;}
    }
    cb_next+=1ms;while(Clock::now()<cb_next)std::this_thread::yield();
  }
  producer.join(); const auto stress_end=Clock::now(); require(coherent,"mixed or regressing command snapshot");
  require(stale_seen&&finished_on_timeout,"producer pause did not trigger simulated callback timeout");

  // 5. Failure paths at control-cycle level.
  auto base=Clock::now(); RuckigJointTrajectory g2({fill(1),fill(2),fill(10)});
  goal={2,base,fill(.41)};
  JointControlCycle exp(guard,g2); JointState f{base,fill(.4),fill(0),true,1}; JointTarget old{1,base-200ms,fill(.41)};
  auto er=exp.tick(f,&old,base); require((er.phase==Phase::braking||er.phase==Phase::stopped)&&er.reason=="target_stale","expired action did not enter stop path");
  RuckigJointTrajectory g3({fill(1),fill(2),fill(10)}); JointControlCycle lost(guard,g3);
  f.received_at=base-60ms; auto lr=lost.tick(f,&goal,base); require(lr.phase==Phase::fault,"stale feedback did not fault");
  RuckigJointTrajectory g4({fill(1),fill(2),fill(10)}); JointControlCycle stop(guard,g4);
  f={base,fill(.4),fill(0),true,1}; auto sr=stop.tick(f,&goal,base,true); require((sr.phase==Phase::braking||sr.phase==Phase::stopped)&&sr.reason=="stop_requested","explicit stop did not enter stop path");
  RuckigJointTrajectory g5({fill(1),fill(2),fill(10)}); JointControlCycle track(guard,g5);
  auto tr=track.tick(f,&goal,base); f.sequence=2;f.received_at=base+1ms;f.position_rad=fill(.6);
  auto tf=track.tick(f,&goal,base+1ms);require(tf.phase==Phase::fault&&tf.reason=="tracking_error","tracking error not latched");
  RuckigJointTrajectory g6({fill(1),fill(2),fill(10)}); JointControlCycle overrun(guard,g6);
  f={base,fill(.4),fill(0),true,1};overrun.tick(f,&goal,base);f.received_at=base+51ms;
  auto orr=overrun.tick(f,&goal,base+51ms);require(orr.phase==Phase::fault&&orr.reason=="cycle_gap","control deadline overrun not faulted");

  auto sg=stats(state_gaps), cg=stats(control_gaps), cb=stats(callback_gaps), ca=stats(command_ages);
  std::ofstream o(out,std::ios::trunc); require(bool(o),"cannot create metrics report");
  o<<"{\n  \"scope\": \"offline synthetic concurrency tests, no SDK or robot\",\n"
   <<"  \"test2_state\": {\"published_frames\":"<<state_published<<",\"observed_latest_sequence\":"<<last<<",\"injected_invalid\":"<<invalid_count<<",\"repeated_cache_reads_detected\":"<<repeated_reads<<",\"state_stale_after_pause\":"<<(state_stale?"true":"false")<<",\"gap_ms_min_p50_p95_p99_max\":["<<sg.min<<","<<sg.p50<<","<<sg.p95<<","<<sg.p99<<","<<sg.max<<"]},\n"
   <<"  \"test3_trajectory\": {\"samples\":"<<samples<<",\"feedback_period_ticks\":10,\"command_snapshots\":"<<trajectory_command_count<<",\"control_gap_ms_min_p50_p95_p99_max\":["<<cg.min<<","<<cg.p50<<","<<cg.p95<<","<<cg.p99<<","<<cg.max<<"],\"max_step_rad\":"<<max_dq<<",\"max_delta_velocity\":"<<max_da<<",\"max_delta_acceleration\":"<<max_dj<<"},\n"
   <<"  \"test4_mailbox\": {\"reads\":"<<reads<<",\"writes\":"<<writes<<",\"coherent\":"<<(coherent?"true":"false")<<",\"stale_seen_after_75ms_pause\":"<<(stale_seen?"true":"false")<<",\"50ms_timeout_condition_detected\":"<<(finished_on_timeout?"true":"false")<<",\"age_ms_min_p50_p95_p99_max\":["<<ca.min<<","<<ca.p50<<","<<ca.p95<<","<<ca.p99<<","<<ca.max<<"],\"consumer_gap_ms_min_p50_p95_p99_max\":["<<cb.min<<","<<cb.p50<<","<<cb.p95<<","<<cb.p99<<","<<cb.max<<"]},\n"
   <<"  \"test5_faults\": {\"expired_action\":\"stop path; target_stale\",\"stale_feedback\":\"fault\",\"tracking_error\":\"fault_latched\",\"explicit_stop\":\"stop path; stop_requested\",\"control_deadline_overrun\":\"cycle_gap fault\",\"SDK setFinished\":\"not exercised\"},\n"
   <<"  \"test6_stress\": {\"duration_s\":"<<std::chrono::duration<double>(stress_end-stress_start).count()<<",\"producer_hz\":"<<writes/std::chrono::duration<double>(stress_end-stress_start).count()<<",\"consumer_hz\":"<<reads/std::chrono::duration<double>(stress_end-stress_start).count()<<",\"consumer_gap_ms_max\":"<<cb.max<<",\"command_age_ms_max\":"<<ca.max<<"}\n}\n";
  o.close(); std::cout<<"PASS async offline validation report="<<out<<" states="<<last<<" commands="<<writes<<" reads="<<reads<<"\n";
  return 0;
} catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
