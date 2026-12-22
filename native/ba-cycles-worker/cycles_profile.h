#pragma once
#include "bsg_reader.h"

#include <cmath>
#include <locale>
#include <sstream>

namespace ba
{
// Optional source settings recorded by the Blender importer. A legacy/native
// snapshot retains the worker defaults. Do not accept sample counts, paths,
// devices, shader data or other job overrides from this record.
struct CyclesProfile {
  int total = 12, diffuse = 4, glossy = 4, transmission = 12, transparent = 8, volume = 0;
  float direct = 0, indirect = 10, filter = 1, exposure = 1;
  bool light_tree = true, transparent_film = false, world_mis = true;
  int map_resolution = 0;
  bool reflective = true, refractive = true, ray_marching = false;
  int volume_steps = 1024;
  float step_rate = 1.0f;
  bool sobol = false;
  int pixel_filter = 2;
  float filter_width = 1.5f, light_threshold = 0.01f;
  bool fast_gi = false;
  int ao_bounces = 1, fast_gi_method = 0;
  float ao_energy = 1.0f, ao_distance = 10.0f;
  bool adaptive_sampling = false;
  float adaptive_threshold = 0.01f;
  int adaptive_min_samples = 0;
  float dither = 0.0f;

  bool operator==(const CyclesProfile &) const = default;

  static CyclesProfile read(const std::string &source)
  {
    CyclesProfile p;
    if (!source.starts_with("ba-blend "))
      return p;
    std::istringstream in(source.substr(9));
    in.imbue(std::locale::classic());
    int version;
    std::string tag;
    if (!(in >> version >> tag) || tag != "cycles-v1")
      return p;
    int fast_gi = 0, method = 0;
    in >> p.total >> p.diffuse >> p.glossy >> p.transmission >> p.transparent >> p.volume >>
        p.direct >> p.indirect >> p.filter >> p.exposure >> p.light_tree >> p.transparent_film >>
        p.world_mis >> p.map_resolution >> fast_gi >> p.ao_bounces >> method >> p.ao_energy >>
        p.ao_distance;
    require(bool(in), "invalid Cycles profile");
    std::string extra_tag;
    if (in >> extra_tag) {
      require(extra_tag == "cycles-v2", "invalid Cycles profile");
      int adaptive = 0;
      require(bool(in >> adaptive >> p.adaptive_threshold >> p.adaptive_min_samples) &&
                  adaptive >= 0 && adaptive <= 1 &&
                  std::isfinite(p.adaptive_threshold) && p.adaptive_threshold >= 0.0f &&
                  p.adaptive_threshold <= 1.0f &&
                  p.adaptive_min_samples >= 0 && p.adaptive_min_samples <= 4096,
              "invalid adaptive sampling settings");
      p.adaptive_sampling = adaptive != 0;
      if (!in.eof()) {
        float dither = 0.0f;
        if (in >> dither) {
          require(std::isfinite(dither) && dither >= 0.0f && dither <= 2.0f,
                  "invalid dither settings");
          p.dither = dither;
        }
      }
    }
    require(in.eof(), "invalid Cycles profile");
    require(fast_gi >= 0 && fast_gi <= 1 && method >= 0 && method <= 1 && p.ao_bounces >= 0 &&
                p.ao_bounces <= 1024,
            "invalid Fast GI settings");
    p.fast_gi = fast_gi != 0;
    p.fast_gi_method = method;
    for (int count : {p.total, p.diffuse, p.glossy, p.transmission, p.transparent, p.volume})
      require(count >= 0 && count < INT32_MAX, "invalid bounce count");
    auto valid = [](float n, float max) { return std::isfinite(n) && n >= 0 && n <= max; };
    // Cycles uses signed row offsets into its (width + 1) x height CDF.
    const int64_t width = p.map_resolution;
    require(width == 0 || (width >= 4 && (width + 1) * (width / 2) <= INT32_MAX),
            "invalid environment map resolution");
    require(valid(p.direct, 1e8f) && valid(p.indirect, 1e8f) && valid(p.filter, 100) &&
                valid(p.exposure, 1e6f) && valid(p.ao_energy, 2147483647.0f) &&
                std::isfinite(p.ao_distance) && p.ao_distance >= 0,
            "invalid Cycles settings");
    return p;
  }
};
} // namespace ba
