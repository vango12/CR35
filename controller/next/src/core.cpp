// Offline E motion kernel extracted from the local jerk sweep implementation.
// Keep its IK, discrete time grid and endpoint roundoff handling unchanged.
#include "cr35_next/core.hpp"
#include "cr35/controller/dsac_action_adapter.hpp"
#include "cr35/controller/safety_supervisor.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cr35::next {
namespace {
using namespace cr35::controller;
using namespace std::chrono_literals;
using namespace Eigen;
using Vec = Matrix<double, 6, 1>;
using Mat = Matrix<double, 6, 6>;
constexpr int capacity = horizon;
constexpr int period = window;
constexpr double dt = .001;
using Pose = Isometry3d;

Joints filled(double v) {
  Joints x;
  x.fill(v);
  return x;
}

Pose pose(const double *p) {
  Quaterniond r(p[6], p[3], p[4], p[5]);
  if (!Map<const Matrix<double, 7, 1>>(p).allFinite() ||
      std::abs(r.norm() - 1.) > 1.e-5)
    throw std::invalid_argument("invalid pose");
  Pose m = Pose::Identity();
  m.translation() = Map<const Vector3d>(p);
  m.linear() = r.normalized().toRotationMatrix();
  return m;
}
struct Arm {
  std::array<Pose, 7> fixed;
  Vec lo, hi;
  Pose goal;
  Arm(const Model &m)
      : lo(Map<const Vec>(m.bounds.lower_rad.data())),
        hi(Map<const Vec>(m.bounds.upper_rad.data())),
        goal(pose(m.goal.data())) {
    if (!lo.allFinite() || !hi.allFinite() || (lo.array() >= hi.array()).any())
      throw std::invalid_argument("invalid bounds");
    for (int i = 0; i < 7; ++i)
      fixed[i] = pose(m.chain[i].data());
  }
  // Joint axes are local +Z. The seventh fixed transform ends at link7.
  Pose fk(const Vec &q, Mat *jac = nullptr) const {
    Pose p = Pose::Identity();
    for (int i = 0; i < 6; ++i) {
      p = p * fixed[i];
      if (jac) {
        jac->block<3, 1>(0, i) = p.translation();
        jac->block<3, 1>(3, i) = p.linear().col(2);
      }
      p.rotate(AngleAxisd(q[i], Vector3d::UnitZ()));
    }
    p = p * fixed[6];
    if (jac)
      for (int i = 0; i < 6; ++i) {
        Vector3d lever = p.translation() - jac->block<3, 1>(0, i);
        jac->block<3, 1>(0, i) = jac->block<3, 1>(3, i).cross(lever);
      }
    return p;
  }
  Vec error(const Pose &p) const {
    AngleAxisd r(goal.linear() * p.linear().transpose());
    Vec e;
    e << goal.translation() - p.translation(), r.axis() * r.angle();
    return e;
  }
  bool solve(const Vec &q, Vec &x) const {
    x = q;
    Vec lower = lo.cwiseMax(q - Vec::Constant(.24));
    Vec upper = hi.cwiseMin(q + Vec::Constant(.24));
    for (int k = 0; k < 15; ++k) {
      Mat j;
      Vec e = error(fk(x, &j));
      if (e.head<3>().norm() < 1.e-6 && e.tail<3>().norm() < 1.e-5)
        return true;
      Vec step = (j.transpose() * j + 1.e-6 * Mat::Identity())
                     .ldlt()
                     .solve(j.transpose() * e);
      if (!step.allFinite())
        return false;
      x = (x + step).cwiseMax(lower).cwiseMin(upper);
    }
    Vec e = error(fk(x));
    return e.head<3>().norm() < .0003 && e.tail<3>().norm() < .002;
  }
};

const RuckigLimits limits{filled(1.), filled(2.), filled(100.)};
const DsacJointDeltaAdapter adapter({"v5-20k", "CR35-35/2.2C", "joint_delta",
                                     "normalized", 95, 6, filled(-1), filled(1),
                                     filled(.03)});
enum class Segment { Track, Brake, Final };
struct Result {
  RuckigSample last;
  int ticks;
  double duration;
};
Result generate(const SafetySupervisor &supervisor, RuckigSample state,
                Segment kind, const Joints &q, const Joints &v, Sample *dest) {
  ruckig::Ruckig<6> otg(dt);
  ruckig::InputParameter<6> in;
  ruckig::OutputParameter<6> out;
  in.current_position = state.position_rad;
  in.current_velocity = state.velocity_rad_s;
  in.current_acceleration = state.acceleration_rad_s2;
  in.target_position = q;
  in.target_velocity = kind == Segment::Track ? v : Joints{};
  in.target_acceleration.fill(0.);
  in.max_velocity = limits.max_velocity_rad_s;
  in.max_acceleration = limits.max_acceleration_rad_s2;
  in.max_jerk = limits.max_jerk_rad_s3;
  in.duration_discretization = ruckig::DurationDiscretization::Discrete;
  if (kind == Segment::Brake) {
    in.control_interface = ruckig::ControlInterface::Velocity;
    in.synchronization = ruckig::Synchronization::None;
  }
  int n = period;
  double duration = 0.;
  for (int i = 0; i < n; ++i) {
    if (otg.update(in, out) < 0)
      throw std::runtime_error("ruckig");
    if (i == 0) {
      duration = out.trajectory.get_duration();
      if (!std::isfinite(duration) || duration < 0.)
        throw std::runtime_error("bad duration");
      if (kind != Segment::Track) {
        if (duration > capacity * dt)
          throw std::runtime_error("horizon");
        n = std::max(1, int(std::ceil(1000 * duration - 1.e-9)));
      }
    }
    if (kind != Segment::Track && i + 1 == n && out.time < duration &&
        duration - out.time <= 1.e-12) {
      std::size_t section = 0;
      out.trajectory.at_time(duration, out.new_position, out.new_velocity,
                             out.new_acceleration, out.new_jerk, section);
    }
    RuckigSample next{out.new_position, out.new_velocity, out.new_acceleration,
                      out.new_jerk};
    if (!supervisor.check_output(next, state, limits).empty())
      throw std::runtime_error("limits");
    dest[i] = next;
    state = next;
    out.pass_to_input(in);
  }
  if (kind != Segment::Track)
    for (int i = 0; i < 6; ++i) {
      if (std::abs(state.velocity_rad_s[i]) > 1.e-7 ||
          std::abs(state.acceleration_rad_s2[i]) > 1.e-7 ||
          (kind == Segment::Final &&
           std::abs(state.position_rad[i] - q[i]) > 1.e-7))
        throw std::runtime_error("unfinished trajectory");
    }
  return {state, n, duration};
}

// All timestamps belong to one monotonic clock, or a single virtual clock in
// replay.
SupervisionConfig config(JointLimits bounds) {
  return {bounds, filled(.001), filled(.01), 1000ms, 5ms};
}
bool valid_start(const SafetySupervisor &check, Sample &s) {
  const auto &bounds = check.config().joints;
  for (int i = 0; i < 6; ++i) {
    auto &a = s.acceleration_rad_s2[i];
    if (std::abs(a) > 2. && std::abs(a) - 2. <= 1.e-12)
      a = std::copysign(2., a);
    const double q = s.position_rad[i], v = s.velocity_rad_s[i];
    if (!std::isfinite(q) || !std::isfinite(v) || !std::isfinite(a) ||
        q < bounds.lower_rad[i] || q > bounds.upper_rad[i] ||
        std::abs(v) > 1. || std::abs(a) > 2.)
      return false;
  }
  return true;
}
bool feedback_ok(const SafetySupervisor &check, const JointState &measured,
                 Clock::time_point now, const Sample &prev) {
  return check.check_feedback(measured, now, &prev).empty() &&
         std::all_of(measured.velocity_rad_s.begin(),
                     measured.velocity_rad_s.end(),
                     [](double x) { return std::abs(x) <= 1. + 1.e-9; });
}
bool planning_feedback_ok(const SafetySupervisor &check,
                          const JointState &measured, Clock::time_point now) {
  const auto &cfg = check.config();
  if (!measured.valid || measured.received_at > now ||
      now - measured.received_at >= cfg.target_timeout)
    return false;
  for (int i = 0; i < 6; ++i)
    if (!std::isfinite(measured.position_rad[i]) ||
        !std::isfinite(measured.velocity_rad_s[i]) ||
        measured.position_rad[i] < cfg.joints.lower_rad[i] ||
        measured.position_rad[i] > cfg.joints.upper_rad[i] ||
        std::abs(measured.velocity_rad_s[i]) > 1. + 1.e-9)
      return false;
  return true;
}
bool same_state(const Sample &a, const Sample &b) {
  return a.position_rad == b.position_rad &&
         a.velocity_rad_s == b.velocity_rad_s &&
         a.acceleration_rad_s2 == b.acceleration_rad_s2;
}
} // namespace

struct Planner::Data {
  explicit Data(const Model &m) : arm(m), check(config(m.bounds)) {}
  Arm arm;
  SafetySupervisor check;
  Proposal p{};
  bool available{};
  std::uint64_t seq{};
  Clock::time_point issued{}, observed{}, received{};
  std::array<Sample, horizon> tail{}, emergency{};
  int offset{}, length{};
  Sample tail_start{};
};
Planner::Planner(const Model &model) : data_(std::make_unique<Data>(model)) {}
Planner::~Planner() = default;
const Proposal *Planner::pending() const noexcept {
  return data_->available ? &data_->p : nullptr;
}

int Planner::brake(const Sample &reference,
                   std::array<Sample, horizon> &out) const {
  Sample s = reference;
  if (!valid_start(data_->check, s))
    throw std::invalid_argument("invalid brake state");
  return generate(data_->check, s, Segment::Brake, {}, {}, out.data()).ticks;
}

Status Planner::brake_block(std::uint64_t sequence,
                            const Sample &latest_reference,
                            Clock::time_point observed, Clock::time_point now,
                            Block &out) const {
  if (!sequence || observed > now ||
      now - observed >= data_->check.config().target_timeout)
    return Status::expired;
  Sample handoff = latest_reference;
  if (!valid_start(data_->check, handoff))
    return Status::invalid;
  try {
    std::array<Sample, horizon> path{};
    const int count = brake(handoff, path);
    Block block{};
    block.sequence = sequence;
    block.observed = block.issued = block.received = block.approved = now;
    block.initial = latest_reference;
    block.phase = Phase::braking;
    block.count = period;
    const int n = std::min(period, count);
    std::copy_n(path.begin(), n, block.samples.begin());
    if (n < period) {
      Sample hold = path[n - 1];
      hold.velocity_rad_s.fill(0.);
      hold.acceleration_rad_s2.fill(0.);
      hold.jerk_rad_s3.fill(0.);
      std::fill(block.samples.begin() + n, block.samples.end(), hold);
    }
    out = block;
    return Status::ok;
  } catch (const std::exception &) {
    return Status::planning_failed;
  }
}

Status Planner::preview(const Action &action, const JointState &measured,
                        const Sample &reference, Clock::time_point now) {
  auto &d = *data_;
  if (!action.sequence)
    return Status::invalid;
  if (action.sequence == d.seq)
    return Status::duplicate;
  if (action.sequence < d.seq ||
      (d.seq && (action.issued < d.issued || action.observed < d.observed ||
                 now < d.received)))
    return Status::out_of_order;
  if (d.available)
    return Status::busy;
  if (action.observed > action.issued || action.issued > now ||
      now - action.observed >= d.check.config().target_timeout)
    return Status::expired;
  Sample state = reference;
  if (!valid_start(d.check, state))
    return Status::invalid;
  // The action is anchored to measurement time, while this candidate starts
  // at a later scheduled handoff state. Tracking against the live reference
  // is checked by Cursor at 1 kHz and again when this block is activated.
  if (!planning_feedback_ok(d.check, measured, now))
    return Status::tracking_error;
  if (d.length && !same_state(d.tail_start, reference))
    return Status::wrong_state;
  auto &p = d.p;
  p.sequence = action.sequence;
  p.observed = action.observed;
  p.issued = action.issued;
  p.received = now;
  p.initial = reference;
  p.continuing = d.length > 0;
  p.final_size = 0;
  auto &diag = p.diagnostics;
  diag.fill(0.);
  try {
    // The action anchor is measured at reception. Propagation starts from the
    // scheduled reference. Ideal feedback makes these equal in the E protocol.
    auto target =
        adapter.to_joint_target(action.sequence, action.issued,
                                measured.position_rad, action.normalized);
    for (int i = 0; i < 6; ++i)
      if (!std::isfinite(target.position_rad[i]) ||
          target.position_rad[i] < d.check.config().joints.lower_rad[i] ||
          target.position_rad[i] > d.check.config().joints.upper_rad[i])
        return Status::invalid;
    const auto &q = target.position_rad;
    Joints v{};
    for (int i = 0; i < 6; ++i) {
      v[i] = .5 * .03 * action.normalized[i] / (period * dt);
      diag[8 + i] = q[i];
      diag[14 + i] = v[i];
    }
    Map<const Vec> current(state.position_rad.data());
    Vec error = d.arm.error(d.arm.fk(current));
    diag[0] = error.head<3>().norm();
    diag[1] = error.tail<3>().norm();
    auto trial = generate(d.check, state, Segment::Track, q, v, p.track.data());
    diag[2] = trial.duration;
    auto stop =
        generate(d.check, trial.last, Segment::Brake, {}, {}, p.stop.data());
    p.stop_size = stop.ticks;
    diag[3] = stop.ticks;
    // Preserve E decision diagnostics even while an existing final path is
    // active.
    if (diag[0] < .25 && diag[1] < .55) {
      Vec qf;
      if (d.arm.solve(current, qf)) {
        Map<Vec> final_q(diag.data() + 20);
        final_q = qf;
        const Vec delta = qf - current;
        const Vec stopped = Map<const Vec>(stop.last.position_rad.data());
        diag[4] =
            (stopped - current).dot(delta) / (delta.squaredNorm() + 1.e-16);
        Joints goal;
        std::copy_n(qf.data(), 6, goal.begin());
        auto end =
            generate(d.check, state, Segment::Final, goal, {}, p.final.data());
        diag[5] = end.ticks;
        diag[6] = (diag[4] >= .75 || end.duration <= .50);
        diag[7] = end.duration;
        if (diag[6])
          p.final_size = end.ticks;
      }
    }
    if (d.length) {
      std::copy_n(d.tail.data() + d.offset, d.length, p.final.data());
      p.final_size = d.length;
    }
    if (p.final_size) {
      p.backup_phase = Phase::positioning;
      p.backup_size = p.final_size;
      std::copy_n(p.final.data(), p.backup_size, p.backup.data());
    } else {
      p.backup_phase = Phase::braking;
      p.backup_size = p.stop_size;
      std::copy_n(p.stop.data(), p.backup_size, p.backup.data());
    }
  } catch (const std::invalid_argument &) {
    return Status::invalid;
  } catch (const std::out_of_range &) {
    return Status::invalid;
  } catch (const std::exception &) {
    return Status::planning_failed;
  }
  d.seq = action.sequence;
  d.issued = action.issued;
  d.observed = action.observed;
  d.received = now;
  d.available = true;
  return Status::ok;
}

Status Planner::resolve(std::uint64_t seq, Verdict verdict,
                        const Sample &latest_reference, Clock::time_point now,
                        Block &out) {
  auto &d = *data_;
  const auto &p = d.p;
  if (!d.available || seq != p.sequence)
    return Status::wrong_version;
  if (now < p.received || now - p.observed >= d.check.config().target_timeout) {
    d.available = false;
    return Status::expired;
  }
  if (verdict != Verdict::accept && verdict != Verdict::veto)
    return Status::invalid;
  if (verdict == Verdict::accept && !same_state(latest_reference, p.initial)) {
    d.available = false;
    return Status::wrong_state;
  }
  Sample handoff = latest_reference;
  if (!valid_start(d.check, handoff))
    return Status::invalid;
  Block result{};
  result.sequence = seq;
  result.observed = p.observed;
  result.issued = p.issued;
  result.received = p.received;
  result.approved = now;
  result.initial = verdict == Verdict::veto ? handoff : p.initial;
  result.count = period;
  if (verdict == Verdict::veto) {
    result.phase = Phase::braking;
    int n;
    try {
      n = brake(handoff, d.emergency);
    } catch (const std::exception &) {
      return Status::planning_failed;
    }
    std::copy_n(d.emergency.begin(), std::min(period, n),
                result.samples.begin());
    Sample hold = d.emergency[n - 1];
    hold.velocity_rad_s.fill(0.);
    hold.acceleration_rad_s2.fill(0.);
    hold.jerk_rad_s3.fill(0.);
    for (int i = n; i < period; ++i)
      result.samples[i] = hold;
    // A veto invalidates every accepted portion of a prior terminal approach.
    // Continue from the requested brake prefix and calculate a fresh candidate.
    d.length = d.offset = 0;
  } else if (p.final_size) {
    result.phase = Phase::positioning;
    result.count = std::min(period, p.final_size);
    if (!p.continuing) {
      d.offset = 0;
      d.length = p.final_size;
      std::copy_n(p.final.begin(), d.length, d.tail.begin());
    }
    std::copy_n(d.tail.data() + d.offset, result.count, result.samples.begin());
    d.offset += result.count;
    d.length -= result.count;
    d.tail_start = result.samples[result.count - 1];
    result.terminal_end = d.length == 0;
  } else {
    result.phase = Phase::tracking;
    result.samples = p.track;
  }
  d.available = false;
  out = result;
  return Status::ok;
}

Cursor::Cursor(JointLimits bounds, Sample start)
    : checker_(config(bounds)), reference_(start) {
  if (!valid_start(checker_, start))
    throw std::invalid_argument("bad initial reference");
}
Status Cursor::activate(const Block &b, Clock::time_point now) noexcept {
  if (fault_)
    return Status::fault;
  if (!b.sequence || b.count < 1 || b.count > period)
    return Status::invalid;
  if (b.sequence <= block_.sequence)
    return Status::wrong_version;
  if (remaining())
    return Status::busy;
  if (b.observed > b.issued || b.issued > b.received ||
      b.received > b.approved || b.approved > now ||
      now - b.observed >= checker_.config().target_timeout)
    return Status::expired;
  if (!same_state(b.initial, reference_))
    return Status::wrong_state;
  block_ = b;
  index_ = 0;
  activated_ = now;
  return Status::ok;
}
Status Cursor::tick(const JointState &measured, Clock::time_point now,
                    Sample &out) noexcept {
  if (fault_)
    return Status::fault;
  if (!remaining() && block_.terminal_end &&
      (block_.phase == Phase::positioning || block_.phase == Phase::braking)) {
    if (now < activated_ ||
        (last_ &&
         (now <= *last_ || now - *last_ > checker_.config().state_timeout))) {
      fault_ = true;
      return Status::expired;
    }
    if (!feedback_ok(checker_, measured, now, reference_)) {
      fault_ = true;
      return Status::tracking_error;
    }
    for (int i = 0; i < 6; ++i)
      if (std::abs(reference_.velocity_rad_s[i]) > 1.e-7 ||
          std::abs(reference_.acceleration_rad_s2[i]) > 1.e-7) {
        fault_ = true;
        return Status::invalid;
      }
    reference_.velocity_rad_s.fill(0.);
    reference_.acceleration_rad_s2.fill(0.);
    reference_.jerk_rad_s3.fill(0.);
    out = reference_;
    if (last_ && now <= *last_) {
      fault_ = true;
      return Status::expired;
    }
    last_ = now;
    return Status::holding;
  }
  if (!remaining())
    return Status::empty;
  if (now < activated_ ||
      (last_ &&
       (now <= *last_ || now - *last_ > checker_.config().state_timeout))) {
    fault_ = true;
    return Status::expired;
  }
  if (!feedback_ok(checker_, measured, now, reference_)) {
    fault_ = true;
    return Status::tracking_error;
  }
  const auto &next = block_.samples[index_];
  if (!checker_.check_output(next, reference_, limits).empty()) {
    fault_ = true;
    return Status::invalid;
  }
  last_ = now;
  reference_ = next;
  out = next;
  ++index_;
  return Status::ok;
}

Status Cursor::rearm_for_emergency_stop(const Sample &latest) noexcept {
  Sample state = latest;
  if (!valid_start(checker_, state))
    return Status::invalid;
  reference_ = state;
  block_ = Block{};
  index_ = 0;
  fault_ = false;
  last_.reset();
  activated_ = Clock::now();
  return Status::ok;
}
} // namespace cr35::next
