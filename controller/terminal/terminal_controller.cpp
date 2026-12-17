// Offline 10 Hz planning. Samples are ordered [ms][q, dq, ddq, jerk][joint].
// No connection to a robot. All geometry is in DSAC world coordinates (metres).
#include "cr35/controller/dsac_action_adapter.hpp"
#include "cr35/controller/safety_supervisor.hpp"
#include <Eigen/Geometry>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
using namespace cr35::controller;
using namespace std::chrono_literals;
using namespace Eigen;
using Vec = Matrix<double,6,1>;
using Mat = Matrix<double,6,6>;
constexpr int capacity = 1600;
constexpr int period = 100;
constexpr double dt = .001;
using Pose = Isometry3d;

Joints filled(double v) {
  Joints x;
  x.fill(v);
  return x;
}
Joints six(const double* p) {
  Joints x;
  std::copy_n(p,6,x.begin());
  return x;
}
Pose pose(const double* p) {
  Quaterniond r(p[6],p[3],p[4],p[5]);
  if (!Map<const Matrix<double,7,1>>(p).allFinite() || std::abs(r.norm()-1.)>1.e-5)
    throw std::invalid_argument("invalid pose");
  Pose m=Pose::Identity();
  m.translation()=Map<const Vector3d>(p);
  m.linear()=r.normalized().toRotationMatrix();
  return m;
}
struct Arm {
  std::array<Pose,7> fixed;
  Vec lo,hi;
  Pose goal;
  Arm(const double* transforms,const double* bounds,const double* target)
      : lo(Map<const Vec>(bounds)),hi(Map<const Vec>(bounds+6)),goal(pose(target)) {
    if (!lo.allFinite() || !hi.allFinite() || (lo.array()>=hi.array()).any())
      throw std::invalid_argument("invalid bounds");
    for (int i=0;i<7;++i) fixed[i]=pose(transforms+7*i);
  }
  // Joint axes are local +Z. The seventh fixed transform ends at link7.
  Pose fk(const Vec& q, Mat* jac=nullptr) const {
    Pose p=Pose::Identity();
    for (int i=0;i<6;++i) {
      p=p*fixed[i];
      if (jac) {
        jac->block<3,1>(0,i)=p.translation();
        jac->block<3,1>(3,i)=p.linear().col(2);
      }
      p.rotate(AngleAxisd(q[i],Vector3d::UnitZ()));
    }
    p=p*fixed[6];
    if (jac) for (int i=0;i<6;++i) {
      Vector3d lever=p.translation()-jac->block<3,1>(0,i);
      jac->block<3,1>(0,i)=jac->block<3,1>(3,i).cross(lever);
    }
    return p;
  }
  Vec error(const Pose& p) const {
    AngleAxisd r(goal.linear()*p.linear().transpose());
    Vec e;
    e << goal.translation()-p.translation(),r.axis()*r.angle();
    return e;
  }
  bool solve(const Vec& q,Vec& x) const {
    x=q;
    Vec lower=lo.cwiseMax(q-Vec::Constant(.24));
    Vec upper=hi.cwiseMin(q+Vec::Constant(.24));
    for (int k=0;k<15;++k) {
      Mat j;
      Vec e=error(fk(x,&j));
      if (e.head<3>().norm()<1.e-6 && e.tail<3>().norm()<1.e-5) return true;
      Vec step=(j.transpose()*j+1.e-6*Mat::Identity()).ldlt().solve(j.transpose()*e);
      if (!step.allFinite()) return false;
      x=(x+step).cwiseMax(lower).cwiseMin(upper);
    }
    Vec e=error(fk(x));
    return e.head<3>().norm()<.0003 && e.tail<3>().norm()<.002;
  }
};

const RuckigLimits limits{filled(1.),filled(2.),filled(10.)};
const DsacJointDeltaAdapter adapter({"v5-20k","CR35-35/2.2C","joint_delta","normalized",95,6,
                                    filled(-1),filled(1),filled(.03)});
enum class Segment { Track, Brake, Final };
struct Result {
  RuckigSample last;
  int ticks;
  double duration;
};
Result generate(const SafetySupervisor& supervisor, RuckigSample state, Segment kind,
                const Joints& q, const Joints& v, double* dest) {
  ruckig::Ruckig<6> otg(dt);
  ruckig::InputParameter<6> in;
  ruckig::OutputParameter<6> out;
  in.current_position=state.position_rad;
  in.current_velocity=state.velocity_rad_s;
  in.current_acceleration=state.acceleration_rad_s2;
  in.target_position=q;
  in.target_velocity=kind==Segment::Track ? v : Joints{};
  in.target_acceleration.fill(0.);
  in.max_velocity=limits.max_velocity_rad_s;
  in.max_acceleration=limits.max_acceleration_rad_s2;
  in.max_jerk=limits.max_jerk_rad_s3;
  in.duration_discretization=ruckig::DurationDiscretization::Discrete;
  if (kind==Segment::Brake) {
    in.control_interface=ruckig::ControlInterface::Velocity;
    in.synchronization=ruckig::Synchronization::None;
  }
  int n=period;
  double duration=0.;
  for (int i=0;i<n;++i) {
    if (otg.update(in,out)<0) throw std::runtime_error("ruckig");
    if (i==0) {
      duration=out.trajectory.get_duration();
      if (!std::isfinite(duration) || duration<0.) throw std::runtime_error("bad duration");
      if (kind!=Segment::Track) {
        if (duration>capacity*dt) throw std::runtime_error("horizon");
        n=std::max(1,int(std::ceil(1000*duration-1.e-9)));
      }
    }
    RuckigSample next{out.new_position,out.new_velocity,out.new_acceleration,out.new_jerk};
    if (!supervisor.check_output(next,state,limits).empty()) throw std::runtime_error("limits");
    for (const auto* row : {&next.position_rad,&next.velocity_rad_s,
                            &next.acceleration_rad_s2,&next.jerk_rad_s3})
      dest=std::copy(row->begin(),row->end(),dest);
    state=next;
    out.pass_to_input(in);
  }
  if (kind!=Segment::Track) for (int i=0;i<6;++i) {
    if (std::abs(state.velocity_rad_s[i])>1.e-7 || std::abs(state.acceleration_rad_s2[i])>1.e-7 ||
        (kind==Segment::Final && std::abs(state.position_rad[i]-q[i])>1.e-7))
      throw std::runtime_error("unfinished trajectory");
  }
  return {state,n,duration};
}
} // namespace

// mode 0/1 = beta 0/0.5, bit 1 = enable terminal IK. Mode 4 brakes immediately.
// Buffers: track[100][4][6], brake and final[1600][4][6], diagnostics[26].
extern "C" __declspec(dllexport) int cr35_plan(const double* transforms,const double* bounds,
    const double* goal,const double* x,const double* u,int mode,
    double* track,double* brake,double* terminal,double* diag) noexcept {
  if (!transforms || !bounds || !goal || !x || !u || !track || !brake || !terminal ||
      !diag || mode<0 || mode>4) return -1;
  try {
    Arm arm(transforms,bounds,goal);
    Map<const Vec> current(x);
    if (!Map<const Matrix<double,18,1>>(x).allFinite() ||
        (current.array()<arm.lo.array()).any() || (current.array()>arm.hi.array()).any() ||
        Map<const Vec>(x+6).cwiseAbs().maxCoeff()>1. || Map<const Vec>(x+12).cwiseAbs().maxCoeff()>2.)
      return -2;
    std::fill_n(diag,26,0.);
    SafetySupervisor supervisor({{six(bounds),six(bounds+6)},filled(.001),filled(.01),150ms,50ms});
    RuckigSample state{six(x),six(x+6),six(x+12),{}};
    Vec error=arm.error(arm.fk(current));
    diag[0]=error.head<3>().norm();
    diag[1]=error.tail<3>().norm();
    if (mode!=4) {
      auto q=adapter.to_joint_target(1,Clock::time_point{},state.position_rad,six(u)).position_rad;
      Joints v{};
      for (int i=0;i<6;++i) {
        if (q[i]<arm.lo[i] || q[i]>arm.hi[i]) return -3;
        v[i]=(mode&1) ? .5*.03*u[i]/(period*dt) : 0.;
        diag[8+i]=q[i];
        diag[14+i]=v[i];
      }
      auto trial=generate(supervisor,state,Segment::Track,q,v,track);
      diag[2]=trial.duration;
      state=trial.last;
    }
    auto stop=generate(supervisor,state,Segment::Brake,{},{},brake);
    diag[3]=stop.ticks;
    if ((mode&2) && diag[0]<.25 && diag[1]<.55) {
      Vec qf;
      if (arm.solve(current,qf)) {
        Map<Vec> final_q(diag+20);
        final_q=qf;
        const Vec delta=qf-current;
        const Vec stopped=Map<const Vec>(stop.last.position_rad.data());
        diag[4]=(stopped-current).dot(delta)/(delta.squaredNorm()+1.e-16);
        auto end=generate(supervisor,{six(x),six(x+6),six(x+12),{}},Segment::Final,
                          six(qf.data()),{},terminal);
        diag[5]=end.ticks;
        diag[6]=(diag[4]>=.75 || end.duration<=.50);
        diag[7]=end.duration;
      }
    }
    return 0;
  } catch (const std::invalid_argument&) {return -4;}
    catch (const std::out_of_range&) {return -5;}
    catch (...) {return -6;}
}
