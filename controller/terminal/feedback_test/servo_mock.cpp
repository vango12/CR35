// Simulation-only timing probe. No vendor SDK, hardware or network. Ideal feedback.
// This is NOT a motion driver. Static-check workload has no effect on the mock.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <thread>
#include <stdexcept>
#include <vector>
#include "cr35/controller/shared_control.hpp"
using namespace cr35::controller;
using namespace std::chrono_literals;
Joints fill(double x){ Joints a; a.fill(x); return a; }
struct Tick { std::uint64_t stamp, seq, calc_ns, published; bool new_target, braking; };
int main(int argc,char** argv) try {
  if(argc!=9) throw std::invalid_argument("session output q1..q6");
  DsacJointDeltaAdapter adapter({"mock","CR35-35/2.2C","joint_delta","normalized",95,6,fill(-1),fill(1),fill(.03)});
  SharedControl bridge(argv[1],adapter,250ms,true);
  JointState state{Clock::now(),{},{},true};
  for(int i=0;i<6;++i)state.position_rad[i]=std::stod(argv[3+i]);
  Joints lo=fill(-6.283185307);lo[2]=-2.93215314;
  Joints hi=lo;for(auto& i:hi)i=-i;
  SafetySupervisor check({{lo,hi},fill(.001),fill(.01),150ms,50ms});
  RuckigLimits limits{fill(1.),fill(2.),fill(100.)};
  ruckig::Ruckig<6> otg(.001);
  ruckig::InputParameter<6> in;
  ruckig::OutputParameter<6> out;
  in.current_position=in.target_position=state.position_rad;
  in.max_velocity=limits.max_velocity_rad_s;
  in.max_acceleration=limits.max_acceleration_rad_s2;
  in.max_jerk=limits.max_jerk_rad_s3;
  in.duration_discretization=ruckig::DurationDiscretization::Discrete;
  RuckigSample prev{state.position_rad,{},{},{}};
  std::vector<Tick> log;
  log.reserve(12000);
  std::cout<<"READY"<<std::endl;
  auto next=Clock::now();
  auto start=next;
  bool braking=false,done=false;
  JointTarget target{};
  std::uint64_t seq=0;
  for(int i=0; i<12000 && !done; ++i) {
    while(Clock::now()<next) std::this_thread::yield();
    auto now=Clock::now();
    auto stamp=cr35_now_ns();
    state.received_at=now;
    if(!check.check_feedback(state,now,&prev).empty())throw std::runtime_error("bad state");
    bool fresh=false;
    if(!braking){
      bool has=bridge.receive(state.position_rad,target);
      if(bridge.should_brake() || (seq && now-target.issued_at>=150ms) || now-start>9s){
        braking=true;
        in.control_interface=ruckig::ControlInterface::Velocity;
        in.synchronization=ruckig::Synchronization::None;
        in.target_velocity.fill(0);
        in.target_acceleration.fill(0);
      }else if(has && target.sequence>seq){
        if(!check.validate(target,state,Clock::now()).accepted)throw std::runtime_error("bad target");
        seq=target.sequence;
        fresh=true;
        in.target_position=target.position_rad;
        for(int j=0;j<6;++j)in.target_velocity[j]=5.*(target.position_rad[j]-state.position_rad[j]);
        in.target_acceleration.fill(0.);
      }
    }
    auto t0=cr35_now_ns();
    auto r=otg.update(in,out);
    auto t1=cr35_now_ns();
    if(r<0)throw std::runtime_error("Ruckig rejected state");
    RuckigSample sample{out.new_position,out.new_velocity,out.new_acceleration,out.new_jerk};
    auto err=check.check_output(sample,prev,limits);
    if(!err.empty())throw std::runtime_error(std::string(err));
    done=braking && r==ruckig::Result::Finished;
    // Feedback corresponds to the beginning of the tick, before applying the next sample.
    bridge.publish(state,prev.acceleration_rad_s2,braking?Phase::braking:(seq?Phase::tracking:Phase::waiting));
    log.push_back({stamp,seq,t1-t0,cr35_now_ns(),fresh,braking});
    out.pass_to_input(in);
    prev=sample;
    state.position_rad=sample.position_rad;
    state.velocity_rad_s=sample.velocity_rad_s;
    next+=1ms;
    if(Clock::now()>next)next=Clock::now()+1ms;
  }
  if(!done)throw std::runtime_error("mock did not finish");
  for(int j=0;j<6;++j)if(std::abs(prev.velocity_rad_s[j])>1e-7 || std::abs(prev.acceleration_rad_s2[j])>1e-7)
    throw std::runtime_error("not at rest");
  std::ofstream file(argv[2]);
  file<<"tick_ns,seq,otg_ns,published_ns,new_target,braking\n";
  for(const auto& t:log)file<<t.stamp<<","<<t.seq<<","<<t.calc_ns<<","<<t.published<<","<<t.new_target<<","<<t.braking<<"\n";
  if(!file)throw std::runtime_error("log failed");
  return 0;
} catch(const std::exception& ex){std::cerr<<ex.what()<<std::endl;return 1;}
