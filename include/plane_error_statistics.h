#pragma once

#include "update_attribution.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace garlio {

struct PlaneErrorStatsConfig {
  double bin_width = 0.001;
  double histogram_max = 0.5;
  double e_low = 0.02;
  double e_high = 0.10;
  double map_threshold = 0.05;
  int flush_every_frames = 50;
  std::string residual_label;
  bool velocity_units = false;
};

inline constexpr std::array<double, 7> kErrorQuantiles{0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99};

struct PlaneErrorSummary {
  std::uint64_t total = 0, valid = 0, invalid = 0;
  std::uint64_t low = 0, middle = 0, high = 0, map_rejected = 0, overflow = 0;
  double mean, stddev, minimum, maximum;
  double signed_mean, rms;
  std::array<double, 7> quantiles;
  std::vector<std::uint64_t> histogram;
  PlaneErrorSummary();
};

// Owns bounded run statistics; only one frame's values are retained for exact quantiles.
class PlaneErrorAccumulator {
 public:
  explicit PlaneErrorAccumulator(const PlaneErrorStatsConfig& config);
  PlaneErrorSummary add(const std::vector<double>& errors);
  PlaneErrorSummary summary() const;
  std::uint64_t frames() const { return frames_; }
  std::size_t bins() const { return run_.histogram.size() - 1; }
 private:
  PlaneErrorStatsConfig config_;
  PlaneErrorSummary run_;
  double m2_ = 0.0;
  double sum_squares_ = 0.0;
  std::uint64_t frames_ = 0;
};

// Creates an exclusive run directory; I/O errors throw so the caller can disable logging.
class PlaneErrorStatsWriter {
 public:
  PlaneErrorStatsWriter(const std::string& root, const PlaneErrorStatsConfig& config,
                       const std::map<std::string, std::string>& metadata);
  void addFrame(std::uint32_t sec, std::uint32_t nsec, const std::vector<double>& errors);
  void finish();
  const std::filesystem::path& directory() const { return directory_; }
 private:
  friend class MappingStatsWriter;
  PlaneErrorStatsWriter(const std::filesystem::path& directory, const PlaneErrorStatsConfig& config,
                       const std::map<std::string, std::string>& metadata, bool create_run);
  void snapshot(const std::string& status);
  PlaneErrorStatsConfig config_;
  PlaneErrorAccumulator accumulator_;
  std::filesystem::path directory_;
  std::ofstream frame_stats_, frame_histogram_;
  bool finished_ = false;
};

struct ResidualSamples {
  std::vector<double> candidates;
  std::vector<double> used;
};

struct FusionResidualFrame {
  UpdateAttribution attribution;
  ResidualSamples lidar_match;
  ResidualSamples radar_fit;
  ResidualSamples radar_prediction;
  bool radar_fit_valid = true;
};

class MappingStatsWriter {
 public:
  MappingStatsWriter(const std::string& root, const PlaneErrorStatsConfig& config,
                     const std::map<std::string, std::string>& metadata);
  void addFrame(std::uint32_t sec, std::uint32_t nsec, const std::vector<double>& local_plane_errors,
                const FusionResidualFrame& frame);
  void finish();
  const std::filesystem::path& directory() const { return directory_; }
 private:
  std::filesystem::path directory_;
  PlaneErrorStatsWriter local_plane_;
  std::ofstream attribution_;
  std::array<std::unique_ptr<PlaneErrorStatsWriter>, 6> residuals_;
};
} // namespace garlio
