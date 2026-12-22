#pragma once

#include <array>
#include <string>
#include <vector>

namespace ba
{

struct DisplayCurve {
  float black, multiplier, low, high, left, right;
  std::array<float, 257> table;
  float evaluate(float x) const;
};

struct Display {
  float exposure = 0.0f;
  float gamma = 1.0f;
  std::string look;
  std::string view = "AgX";
  std::vector<DisplayCurve> curves;
  bool film_like = false;
  float dither = 0.0f;
  void apply_curves(float *pixel) const;
};

void validate_display(const Display &display);

void convert_frame(const std::vector<float> &rgba, int width, int height, const Display &display,
                   float *linear, unsigned char *pixels);

void write_images(const std::vector<float> &rgba, int width, int height, const Display &display,
                  const std::string &exr, const std::string &png);

struct NamedExrChannel {
  const float *pixels;
  int stride;
  int offset;
};

void write_named_exr(int width, int height, const std::string &path,
                     const std::vector<std::string> &channel_names,
                     const std::vector<NamedExrChannel> &channels);

} // namespace ba
