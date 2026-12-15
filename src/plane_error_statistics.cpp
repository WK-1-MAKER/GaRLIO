#include "plane_error_statistics.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace garlio {
namespace {
constexpr double missing() { return std::numeric_limits<double>::quiet_NaN(); }

double fraction(std::uint64_t count, std::uint64_t total) {
  return total ? static_cast<double>(count) / total : missing();
}
void updateMoment(double value, std::uint64_t count, double& mean, double& m2) {
  if (count == 1) { mean = value; m2 = 0.0; return; }
  const double delta = value - mean;
  mean += delta / count;
  m2 += delta * (value - mean);
}
const char* unitSuffix(const PlaneErrorStatsConfig& config) {
  return config.velocity_units ? "_mps" : "_m";
}

void summaryHeader(std::ostream& out, const PlaneErrorStatsConfig& config) {
  const auto suffix = unitSuffix(config);
  out << "total_points,valid_points,invalid_points,invalid_fraction";
  for (const auto* name : {"mean", "stddev", "min", "max", "p10", "p25", "p50", "p75", "p90", "p95", "p99"}) {
    out << ',' << name << suffix;
  }
  if (config.residual_label.empty()) {
    out << ",low_count,middle_count,high_count,low_fraction,middle_fraction,high_fraction"
        << ",map_rejected_count,map_rejected_fraction";
  } else {
    out << ",signed_mean" << suffix << ",rms" << suffix;
  }
  out << ",overflow_count,overflow_fraction\n";
}
void summaryRow(std::ostream& out, const PlaneErrorSummary& s, const PlaneErrorStatsConfig& config) {
  out << s.total << ',' << s.valid << ',' << s.invalid << ',' << fraction(s.invalid, s.total)
      << ',' << s.mean << ',' << s.stddev << ',' << s.minimum << ',' << s.maximum;
  for (double q : s.quantiles) out << ',' << q;
  if (config.residual_label.empty()) {
    out << ',' << s.low << ',' << s.middle << ',' << s.high
        << ',' << fraction(s.low, s.valid) << ',' << fraction(s.middle, s.valid)
        << ',' << fraction(s.high, s.valid) << ',' << s.map_rejected << ',' << fraction(s.map_rejected, s.valid);
  } else {
    out << ',' << s.signed_mean << ',' << s.rms;
  }
  out << ',' << s.overflow
      << ',' << fraction(s.overflow, s.valid) << '\n';
}
std::string csv(const std::string& value) {
  if (value.find_first_of(",\"\n\r") == std::string::npos) return value;
  std::string escaped = "\"";
  for (char c : value) { if (c == '"') escaped += '"'; escaped += c; }
  return escaped + '"';
}
std::ofstream openFile(const std::filesystem::path& path) {
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(path);
  out << std::setprecision(17);
  return out;
}
std::string timestamp(std::uint32_t sec, std::uint32_t nsec) {
  std::ostringstream out;
  out << sec << '.' << std::setfill('0') << std::setw(9) << nsec;
  return out.str();
}

std::filesystem::path createRunDirectory(const std::filesystem::path& root) {
  if (root.empty()) throw std::invalid_argument("Statistics output directory is empty");
  std::filesystem::create_directories(root);
  const auto id = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
  for (unsigned suffix = 0; ; ++suffix) {
    const auto directory = root / ("run_" + std::to_string(id) + "_" + std::to_string(suffix));
    if (std::filesystem::create_directory(directory)) return directory;
  }
}
} // namespace

PlaneErrorSummary::PlaneErrorSummary()
    : mean(missing()), stddev(missing()), minimum(missing()), maximum(missing()),
      signed_mean(missing()), rms(missing()) {
  quantiles.fill(missing());
}

PlaneErrorAccumulator::PlaneErrorAccumulator(const PlaneErrorStatsConfig& config) : config_(config) {
  if (!std::isfinite(config.bin_width) || config.bin_width <= 0.0 ||
      !std::isfinite(config.histogram_max) || config.histogram_max <= 0.0 ||
      config.histogram_max / config.bin_width > 100000 ||
      !std::isfinite(config.e_low) || config.e_low < 0.0 ||
      !std::isfinite(config.e_high) || config.e_high <= config.e_low ||
      !std::isfinite(config.map_threshold) || config.map_threshold < 0.0 ||
      config.flush_every_frames < 1) {
    throw std::invalid_argument("Invalid plane-error statistics configuration (maximum 100000 bins)");
  }
  run_.histogram.assign(static_cast<std::size_t>(std::ceil(config.histogram_max / config.bin_width)) + 1, 0);
}

PlaneErrorSummary PlaneErrorAccumulator::add(const std::vector<double>& errors) {
  PlaneErrorSummary frame;
  frame.total = errors.size();
  frame.histogram.assign(run_.histogram.size(), 0);
  std::vector<double> sorted;
  sorted.reserve(errors.size());
  double frame_m2 = 0.0;
  double frame_sum_squares = 0.0;
  const bool residuals = !config_.residual_label.empty();
  for (double sample : errors) {
    if (!std::isfinite(sample) || (!residuals && sample < 0.0)) { ++frame.invalid; continue; }
    const double e = std::abs(sample);
    sorted.push_back(e);
    ++frame.valid;
    updateMoment(e, frame.valid, frame.mean, frame_m2);
    updateMoment(e, ++run_.valid, run_.mean, m2_);
    auto bin = e >= config_.histogram_max ? bins() :
        std::min(bins() - 1, static_cast<std::size_t>(e / config_.bin_width));
    // Division can round across a boundary; use the same edges exported to CSV.
    if (bin < bins()) {
      if (bin > 0 && e < bin * config_.bin_width) --bin;
      else if (bin + 1 < bins() && e >= (bin + 1) * config_.bin_width) ++bin;
    }
    ++frame.histogram[bin];
    if (residuals) {
      if (frame.valid == 1) frame.signed_mean = sample;
      else frame.signed_mean += (sample - frame.signed_mean) / frame.valid;
      if (run_.valid == 1) run_.signed_mean = sample;
      else run_.signed_mean += (sample - run_.signed_mean) / run_.valid;
      frame_sum_squares += sample * sample;
      sum_squares_ += sample * sample;
    } else {
      if (e <= config_.e_low) ++frame.low;
      else if (e < config_.e_high) ++frame.middle;
      else ++frame.high;
      if (e > config_.map_threshold) ++frame.map_rejected;
    }
  }
  if (frame.valid) {
    std::sort(sorted.begin(), sorted.end());
    frame.minimum = sorted.front();
    frame.maximum = sorted.back();
    frame.stddev = std::sqrt(std::max(0.0, frame_m2 / frame.valid));
    if (residuals) frame.rms = std::sqrt(frame_sum_squares / frame.valid);
    for (std::size_t i = 0; i < kErrorQuantiles.size(); ++i) {
      const double rank = kErrorQuantiles[i] * (sorted.size() - 1);
      const auto lo = static_cast<std::size_t>(rank);
      const auto hi = std::min(lo + 1, sorted.size() - 1);
      frame.quantiles[i] = sorted[lo] + (rank - lo) * (sorted[hi] - sorted[lo]);
    }
    run_.minimum = std::isnan(run_.minimum) ? frame.minimum : std::min(run_.minimum, frame.minimum);
    run_.maximum = std::isnan(run_.maximum) ? frame.maximum : std::max(run_.maximum, frame.maximum);
  }
  frame.overflow = frame.histogram.back();
  run_.total += frame.total;
  run_.invalid += frame.invalid;
  run_.low += frame.low;
  run_.middle += frame.middle;
  run_.high += frame.high;
  run_.map_rejected += frame.map_rejected;
  run_.overflow += frame.overflow;
  for (std::size_t b = 0; b < frame.histogram.size(); ++b) run_.histogram[b] += frame.histogram[b];
  ++frames_;
  return frame;
}

PlaneErrorSummary PlaneErrorAccumulator::summary() const {
  auto result = run_;
  if (!result.valid) return result;
  result.stddev = std::sqrt(std::max(0.0, m2_ / result.valid));
  if (!config_.residual_label.empty()) result.rms = std::sqrt(sum_squares_ / result.valid);
  for (std::size_t q = 0; q < kErrorQuantiles.size(); ++q) {
    const double target = kErrorQuantiles[q] * result.valid;
    std::uint64_t before = 0;
    for (std::size_t b = 0; b < bins(); ++b) {
      const auto count = result.histogram[b];
      if (count && before + count >= target) {
        const double lower = b * config_.bin_width;
        const double upper = std::min(config_.histogram_max, (b + 1) * config_.bin_width);
        result.quantiles[q] = std::clamp(lower + (upper - lower) * (target - before) / count,
                                         result.minimum, result.maximum);
        break;
      }
      before += count;
    }
    // Quantiles in the unbounded overflow bin remain NaN.
  }
  return result;
}

PlaneErrorStatsWriter::PlaneErrorStatsWriter(const std::string& root, const PlaneErrorStatsConfig& config,
                                           const std::map<std::string, std::string>& metadata)
    : PlaneErrorStatsWriter(root, config, metadata, true) {}

PlaneErrorStatsWriter::PlaneErrorStatsWriter(const std::filesystem::path& root, const PlaneErrorStatsConfig& config,
                                           const std::map<std::string, std::string>& metadata, bool create_run)
    : config_(config), accumulator_(config) {
  directory_ = create_run ? createRunDirectory(root) : root;
  if (!create_run) std::filesystem::create_directories(directory_);
  frame_stats_ = openFile(directory_ / "e_frame_stats.csv");
  frame_histogram_ = openFile(directory_ / "e_frame_histogram.csv");
  frame_stats_ << "frame_id,timestamp,";
  summaryHeader(frame_stats_, config);
  frame_histogram_ << "frame_id,timestamp";
  for (std::size_t b = 0; b < accumulator_.bins(); ++b) frame_histogram_ << ",bin_" << b;
  frame_histogram_ << ",overflow\n";
  auto out = openFile(directory_ / "metadata.csv");
  out << "key,value\nformat_version," << (config.residual_label.empty() ? 1 : 2)
      << "\nerror_unit," << (config.velocity_units ? "m/s" : "m") << "\nquantile_method_frame,linear_n_minus_1\n"
      << "quantile_method_run,histogram_uniform_within_bin\n"
      << "stddev_method,population\nrun_weighting,all_valid_observations\n";
  if (config.residual_label.empty()) {
    out << "sample_stage,after_dynamic_removal_before_map_matching\n"
        << "startup_frames,excluded_until_existing_map_is_available\n"
        << "e_low_m," << config.e_low << "\ne_high_m," << config.e_high
        << "\nmap_threshold_m," << config.map_threshold << '\n';
  } else {
    out << "residual_label," << csv(config.residual_label) << "\n"
        << "distribution_values,absolute_residual\n"
        << "sample_stage,first_iteration_of_first_joint_update\n"
        << "frame_timestamp_source,synchronized_radar_pcl_header_microsecond_precision\n";
  }
  const auto suffix = unitSuffix(config);
  out << "bin_width" << suffix << ',' << config.bin_width
      << "\nhistogram_max" << suffix << ',' << config.histogram_max
      << "\nflush_every_frames," << config.flush_every_frames << '\n';
  for (const auto& entry : metadata) out << csv(entry.first) << ',' << csv(entry.second) << '\n';
  out.close();
  snapshot("running");
}

void PlaneErrorStatsWriter::addFrame(std::uint32_t sec, std::uint32_t nsec,
                                   const std::vector<double>& errors) {
  if (finished_) throw std::logic_error("Statistics session is already complete");
  if (nsec >= 1000000000) throw std::invalid_argument("Invalid nanosecond timestamp");
  const auto s = accumulator_.add(errors);
  const auto frame = accumulator_.frames();
  const auto time = timestamp(sec, nsec);
  frame_stats_ << frame << ',' << time << ',';
  summaryRow(frame_stats_, s, config_);
  frame_histogram_ << frame << ',' << time;
  for (auto count : s.histogram) frame_histogram_ << ',' << count;
  frame_histogram_ << '\n';
  if (frame % config_.flush_every_frames == 0) snapshot("running");
}

void PlaneErrorStatsWriter::snapshot(const std::string& status) {
  frame_stats_.flush();
  frame_histogram_.flush();
  const auto s = accumulator_.summary();
  const auto summary_tmp = directory_ / "e_run_summary.csv.tmp";
  auto summary_file = openFile(summary_tmp);
  summary_file << "status,frames,";
  summaryHeader(summary_file, config_);
  summary_file << status << ',' << accumulator_.frames() << ',';
  summaryRow(summary_file, s, config_);
  summary_file.close();
  const auto hist_tmp = directory_ / "e_run_histogram.csv.tmp";
  auto hist_file = openFile(hist_tmp);
  const auto suffix = unitSuffix(config_);
  hist_file << "bin_id,lower" << suffix << ",upper" << suffix << ",count,fraction,cumulative_fraction\n";
  std::uint64_t cumulative = 0;
  for (std::size_t b = 0; b < s.histogram.size(); ++b) {
    cumulative += s.histogram[b];
    hist_file << b << ',' << std::min(config_.histogram_max, b * config_.bin_width) << ',';
    if (b == accumulator_.bins()) hist_file << "inf";
    else hist_file << std::min(config_.histogram_max, (b + 1) * config_.bin_width);
    hist_file << ',' << s.histogram[b] << ',' << fraction(s.histogram[b], s.valid)
              << ',' << fraction(cumulative, s.valid) << '\n';
  }
  hist_file.close();
  std::filesystem::rename(hist_tmp, directory_ / "e_run_histogram.csv");
  std::filesystem::rename(summary_tmp, directory_ / "e_run_summary.csv");
}

void PlaneErrorStatsWriter::finish() {
  if (finished_) return;
  snapshot("complete");
  frame_stats_.close();
  frame_histogram_.close();
  finished_ = true;
}

MappingStatsWriter::MappingStatsWriter(const std::string& root, const PlaneErrorStatsConfig& config,
                                       const std::map<std::string, std::string>& metadata)
    : directory_(createRunDirectory(root)),
      local_plane_(directory_ / "local_plane", config, metadata, false),
      attribution_(openFile(directory_ / "update_attribution.csv")) {
  attribution_ << "frame_id,timestamp,lidar_position_ratio,radar_position_ratio,"
                  "lidar_attitude_ratio,radar_attitude_ratio\n";
  const std::array<const char*, 3> signals{"lidar_match", "radar_fit", "radar_prediction"};
  const std::array<const char*, 3> labels{"LiDAR map matching residual", "Radar Doppler fit residual",
                                          "Radar Doppler prediction residual"};
  for (std::size_t i = 0; i < signals.size(); ++i) {
    auto residual_config = config;
    residual_config.velocity_units = i != 0;
    residual_config.residual_label = labels[i];
    const auto signal_dir = directory_ / signals[i];
    residuals_[2 * i].reset(new PlaneErrorStatsWriter(signal_dir / "candidates", residual_config,
                                                      {{"population", "candidates"}}, false));
    residuals_[2 * i + 1].reset(new PlaneErrorStatsWriter(signal_dir / "used", residual_config,
                                                       {{"population", "used"}}, false));
  }
}

void MappingStatsWriter::addFrame(std::uint32_t sec, std::uint32_t nsec,
                                  const std::vector<double>& local_plane_errors, const FusionResidualFrame& frame) {
  local_plane_.addFrame(sec, nsec, local_plane_errors);
  const std::array<const ResidualSamples*, 3> samples{&frame.lidar_match, &frame.radar_fit, &frame.radar_prediction};
  for (std::size_t i = 0; i < samples.size(); ++i) {
    residuals_[2 * i]->addFrame(sec, nsec, samples[i]->candidates);
    residuals_[2 * i + 1]->addFrame(sec, nsec, samples[i]->used);
  }
  const auto id = local_plane_.accumulator_.frames();
  const auto& shares = frame.attribution;
  attribution_ << id << ',' << timestamp(sec, nsec) << ','
               << shares.position.lidar << ',' << shares.position.radar << ','
               << shares.attitude.lidar << ',' << shares.attitude.radar << '\n';
  if (id % local_plane_.config_.flush_every_frames == 0) attribution_.flush();
}

void MappingStatsWriter::finish() {
  if (attribution_.is_open()) attribution_.close();
  local_plane_.finish();
  for (auto& writer : residuals_) writer->finish();
}
} // namespace garlio
