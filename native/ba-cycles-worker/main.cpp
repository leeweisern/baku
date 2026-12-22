#include "live.h"
#include "aovs.h"
#include "bake.h"
#include "external.h"
#include "cycles_limits.h"

#include "device/device.h"
#include "scene/background.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "session/output_driver.h"
#include "session/session.h"
#include "util/log.h"
#include "util/path.h"

#include <OpenImageIO/sysutil.h>

#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ba
{
using namespace ccl;

struct Scratch {
  fs::path path;
  Scratch()
  {
    std::random_device rng;
    path = fs::temp_directory_path() /
           ("ba-cycles-" + std::to_string(rng()) + "-" + std::to_string(rng()));
#ifdef _WIN32
    require(fs::create_directory(path), "creating scratch directory failed");
#else
    require(::mkdir(path.c_str(), 0700) == 0, "creating scratch directory failed");
#endif
  }
  ~Scratch()
  {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

// Snapshot both inputs before verifying the bytes. A read-only mapping alone
// would not freeze the contents of a file still held by another process.
std::vector<uint8_t> load(const std::string &path)
{
#ifndef _WIN32
  int fd;
  if (path.starts_with("fd:")) {
    auto end = path.data() + path.size();
    auto parsed = std::from_chars(path.data() + 3, end, fd);
    require(parsed.ec == std::errc{} && parsed.ptr == end && fd >= 0, "invalid file descriptor");
    fd = dup(fd);
  } else {
    fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  }
  require(fd >= 0, "cannot open input");
  struct Close {
    int fd;
    ~Close() { close(fd); }
  } guard{fd};
  struct stat st{};
  require(!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size >= 0 &&
              uint64_t(st.st_size) <= std::vector<uint8_t>().max_size(),
          "invalid input file size or type");
  std::vector<uint8_t> data(st.st_size);
  for (size_t i = 0; i < data.size();) {
    auto n = pread(fd, data.data() + i, std::min(data.size() - i, size_t(1) << 26), i);
    if (n < 0 && errno == EINTR)
      continue;
    require(n > 0, "short input read");
    i += n;
  }
#else
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  auto len = in.tellg();
  require(len >= 0 && uint64_t(len) <= std::vector<uint8_t>().max_size(), "invalid input size");
  std::vector<uint8_t> data(static_cast<size_t>(len));
  require(bool(in.seekg(0).read(reinterpret_cast<char *>(data.data()), len)), "short input read");
#endif
  return data;
}

struct Combined final : OutputDriver {
  std::vector<float> pixels;
  bool complete = false;
  explicit Combined(size_t count) : pixels(count * 4) {}
  void write_render_tile(const Tile &tile) override
  {
    complete = tile.size == tile.full_size &&
               size_t(tile.size.x) * tile.size.y * 4 == pixels.size() &&
               tile.get_pass_pixels("Combined", 4, pixels.data());
  }
};

void checkpoint(const char *phase)
{
#ifdef __linux__
  using namespace std::chrono;
  auto now = duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
  long long start = 0;
  if (auto *s = std::getenv("BA_START_NS"))
    start = std::strtoll(s, nullptr, 10);
  long pages = 0, rss = 0;
  std::ifstream("/proc/self/statm") >> pages >> rss;
  std::cerr << phase << " rss=" << rss * sysconf(_SC_PAGESIZE);
  if (start)
    std::cerr << " ms=" << (now - start) / 1e6;
  std::cerr << '\n';
#else
  (void)phase;
#endif
}

DeviceInfo select_device(const std::string &name)
{
  require(name == "CPU" || name == "OPTIX" || name == "METAL", "unsupported device");
  auto type = Device::type_from_string(name.c_str());
  for (auto info : Device::available_devices(DEVICE_MASK(type))) {
    if (info.type == type && info.error_msg.empty()) {
      if (type == DEVICE_METAL)
        info.use_hardware_raytracing = true;
      return info;
    }
  }
  throw std::runtime_error("requested device unavailable: " + name);
}

void apply_profile(Scene &scene, const CyclesProfile &profile)
{
  auto *integrator = scene.integrator;
  integrator->set_sampling_pattern(profile.sobol ? SAMPLING_PATTERN_TABULATED_SOBOL :
                                                   SAMPLING_PATTERN_BLUE_NOISE_PURE);
  integrator->set_light_sampling_threshold(profile.light_threshold);
  scene.film->set_filter_type(FilterType(profile.pixel_filter));
  scene.film->set_filter_width(profile.filter_width);
  integrator->set_max_bounce(profile.total);
  integrator->set_max_diffuse_bounce(profile.diffuse);
  integrator->set_max_glossy_bounce(profile.glossy);
  integrator->set_max_transmission_bounce(profile.transmission);
  integrator->set_transparent_max_bounce(profile.transparent);
  integrator->set_max_volume_bounce(profile.volume);
  integrator->set_caustics_reflective(profile.reflective);
  integrator->set_caustics_refractive(profile.refractive);
  integrator->set_volume_ray_marching(profile.ray_marching);
  integrator->set_volume_max_steps(profile.volume_steps);
  integrator->set_volume_step_rate(profile.step_rate);
  integrator->set_sample_clamp_direct(profile.direct);
  integrator->set_sample_clamp_indirect(profile.indirect);
  integrator->set_filter_glossy(profile.filter);
  integrator->set_ao_bounces(profile.fast_gi ? profile.ao_bounces : 0);
  integrator->set_ao_factor(profile.fast_gi && profile.fast_gi_method == 0 ? profile.ao_energy : 0.0f);
  integrator->set_ao_additive_factor(profile.fast_gi && profile.fast_gi_method == 1 ? profile.ao_energy :
                                                                                      0.0f);
  integrator->set_ao_distance(profile.ao_distance);
  integrator->set_use_adaptive_sampling(profile.adaptive_sampling);
  integrator->set_adaptive_threshold(profile.adaptive_threshold);
  integrator->set_adaptive_min_samples(profile.adaptive_min_samples);
  integrator->set_use_light_tree(profile.light_tree);
  if (integrator->use_light_tree_is_modified())
    scene.light_manager->tag_update(&scene, LightManager::UPDATE_ALL);
  integrator->tag_update(&scene, Integrator::UPDATE_NONE);
  scene.film->set_exposure(profile.exposure);
  // Light roulette without the light tree also depends on film exposure.
  if (scene.film->exposure_is_modified())
    integrator->tag_modified();
  scene.background->set_transparent(profile.transparent_film);
  scene.background->tag_update(&scene);
}

void configure(Scene &scene, const Settings &job, const AovPlan *aovs)
{
  auto *integrator = scene.integrator;
  integrator->set_seed(job.seed);
  integrator->set_aa_samples(job.samples);
  apply_profile(scene, job.profile);
  // Match Blender's combined-pass catcher compositing. Explicit AOV
  // plates retain their separate coverage and transparent-film contract.
  scene.film->set_use_approximate_shadow_catcher(aovs == nullptr);
  integrator->set_use_denoise(job.denoise);
  integrator->set_denoiser_type(DENOISER_OPENIMAGEDENOISE);
  integrator->set_denoise_use_gpu(false);
  integrator->set_denoiser_prefilter(DENOISER_PREFILTER_ACCURATE);
  if (aovs) {
    add_aov_passes(scene, *aovs);
  } else {
    auto *pass = scene.create_node<Pass>();
    pass->set_type(PASS_COMBINED);
    pass->set_name(ustring("Combined"));
  }
}

void configure(Scene &scene, const Settings &job)
{
  configure(scene, job, nullptr);
}

int run(int argc, char **argv)
{
  const std::string_view arg1 = argc > 1 ? argv[1] : "";
  if (argc == 2 && (arg1 == "--help" || arg1 == "-h")) {
    std::cout << R"(ba-cycles-worker --scene FILE --arena FILE [--device CPU|OPTIX|METAL]
  --validate | --out-exr FILE [--out-png FILE] | --out-png FILE
  --oidn (alias --denoise)
  --aovs beauty,alpha,normal,depth,albedo,emission,diffuse_direct,glossy_direct,transmittance,holdout
    [--transparent-film | --holdout-object HEX_ID] [--depth-bg 0..65504]
  --bake-object HEX_ID --bake-type TYPE [--bake-margin PX]
  --lease-object HEX_ID --lease JSON
ba-cycles-worker --serve stdio [--device CPU|OPTIX|METAL] [--oidn]
ba-cycles-worker --dump-node-registry | --version [--features] | --features | -h | --help
)";
    return 0;
  }
  if ((argc == 2 && (arg1 == "--features" || arg1 == "--version")) ||
      (argc == 3 && arg1 == "--version" && std::string_view(argv[2]) == "--features")) {
    if (arg1 == "--version")
      std::cout << "ba-cycles-worker BSG1 Cycles 5.3.0\n";
    if (arg1 == "--features" || argc == 3)
      std::cout << "features=aovs,bake,serve,motion,hair,"
#ifdef WITH_OPENVDB
                   "volume,"
#endif
                   "external_lease\n";
    return 0;
  }
  log_init(nullptr);
  const auto base = fs::path(OIIO::Sysutil::this_program_path()).parent_path();
  const auto config = (base / "colormanagement" / "config.ocio").string();
  // Blender 5.3 sRGB/AgX uses this config and a tetrahedral display LUT.
  auto pinned = [&](const fs::path &file, std::string_view expected) {
    auto bytes = load(file.string());
    require(hex(digest({reinterpret_cast<const char *>(bytes.data()), bytes.size()})) == expected,
            "OCIO resource mismatch");
  };
  pinned(config, "1dfe785b6f59ac04860153646bcd1f39b7d90c2ccf27bf66df720fac452f9286");
  pinned(base / "colormanagement/luts/AgX_Base_sRGB.cube",
         "91f6d8a1db553d95621b93cc634e9086bfc66b8a31075257f0bc0e70ab1914d3");
#ifdef _WIN32
  require(!_putenv_s("OCIO", config.c_str()), "setting OCIO failed");
#else
  require(!setenv("OCIO", config.c_str(), 1), "setting OCIO failed");
#endif
  Scratch scratch;
  path_init(base.string(), scratch.path.string());
  if (argc == 2 && std::string_view(argv[1]) == "--dump-node-registry") {
    std::cout << registry_json() << '\n';
    return 0;
  }
  std::map<std::string, std::string> options;
  bool validate = false, denoise = false, transparent_film = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--transparent-film") {
      require(!transparent_film, "duplicate --transparent-film");
      transparent_film = true;
      continue;
    }
    if (arg == "--oidn" || arg == "--denoise") {
      denoise = true;
      continue;
    }
    if (arg == "--validate") {
      validate = true;
      continue;
    }
    require(i + 1 < argc && (arg == "--scene" || arg == "--arena" || arg == "--out-exr" ||
                             arg == "--out-png" || arg == "--device" || arg == "--serve" ||
                             arg == "--aovs" || arg == "--holdout-object" ||
                             arg == "--depth-bg" || arg == "--bake-object" ||
                             arg == "--bake-type" || arg == "--bake-margin" ||
                             arg == "--lease" || arg == "--lease-object"),
            "invalid worker arguments");
    require(options.emplace(arg, argv[++i]).second, "duplicate option");
  }
  const bool live = options.contains("--serve");
  if (live)
    require(options.at("--serve") == "stdio" && !validate &&
                options.size() == 1 + options.count("--device"),
            "usage: ba-cycles-worker --serve stdio [--device CPU|OPTIX|METAL] [--oidn]");
  const bool baking = options.contains("--bake-object");
  const bool leased = options.contains("--lease");
  require(baking == options.contains("--bake-type") &&
              (baking || !options.contains("--bake-margin")) &&
              (!baking || (!leased && !validate && !denoise)),
          "expected --bake-object ID --bake-type TYPE [--bake-margin PX] without OIDN");
  require(leased == options.contains("--lease-object") && (!leased || !validate),
          "expected --lease-object ID --lease JSON");
  int margin = 0;
  if (options.contains("--bake-margin")) {
    const auto &arg = options.at("--bake-margin");
    auto end = arg.data() + arg.size();
    auto value = std::from_chars(arg.data(), end, margin);
    require(value.ec == std::errc{} && value.ptr == end && margin >= 0 && margin <= 32767,
            "invalid bake margin");
  }
  auto exr = options["--out-exr"], png = options["--out-png"];
  require(live || (!options["--scene"].empty() && !options["--arena"].empty() &&
                   (validate ? exr.empty() && png.empty() : exr != png)),
          "usage: ba-cycles-worker --scene FILE --arena FILE [--device CPU|OPTIX|METAL] [--oidn] "
          "(--validate | --out-exr FILE | --out-png FILE | both outputs)");

  const bool aov_mode = options.contains("--aovs");
  require(!aov_mode || (!live && !validate && !baking && !exr.empty()),
          "--aovs requires a one-shot --out-exr render");
  AovPlan aovs;
  if (aov_mode) {
    aovs = AovPlan::parse(options.at("--aovs"));
    require(png.empty() || aovs.has(AovKind::Beauty),
            "--out-png with --aovs requires beauty");
  }

  float depth_bg = 65504.0f;
  if (options.contains("--depth-bg")) {
    const auto &arg = options.at("--depth-bg");
    size_t end = 0;
    depth_bg = std::stof(arg, &end);
    require(aovs.has(AovKind::Depth) && end == arg.size() && depth_bg >= 0 && depth_bg <= 65504,
            "--depth-bg requires the depth AOV and a value in 0..65504");
  }
  const bool holdout = options.contains("--holdout-object");
  require(!transparent_film || (aov_mode && !holdout),
          "--transparent-film requires --aovs and cannot isolate a holdout object");
  require(!holdout || aovs.has(AovKind::Holdout),
          "--holdout-object requires the holdout AOV");

  require((exr.empty() || fs::path(exr).extension() == ".exr") &&
              (png.empty() || fs::path(png).extension() == ".png"),
          "output format mismatch");

#if defined(__GLIBC__)
  // Large sync allocations move between TBB threads on successive frames.
  // Limit stranded free space in per-thread arenas on long-lived GPU workers.
  // Leave explicit allocator policies and CPU renders alone.
  if (live && options.contains("--device") && options.at("--device") == "OPTIX" &&
      !std::getenv("MALLOC_ARENA_MAX") && !std::getenv("GLIBC_TUNABLES"))
    mallopt(M_ARENA_MAX, 4);
#endif
  SessionParams params;
  params.device = select_device(options.contains("--device") ? options.at("--device") : "CPU");
  params.denoise_device =
      live && !denoise && params.device.type == DEVICE_OPTIX ? params.device : select_device("CPU");
  params.background = params.headless = true;
  params.use_auto_tile = false;
  SceneParams scene_params;
  // A lease supplies local-space positions. Keep transforms on the TLAS.
  scene_params.bvh_type = (live || leased) ? BVH_TYPE_DYNAMIC : BVH_TYPE_STATIC;
  scene_params.use_texture_cache = false;
  Session session(params, scene_params);
  require(!session.device->have_error(), "Cycles device initialization failed");
  checkpoint("session");
  std::cerr << "device=" << params.device.description << " id=" << params.device.id << '\n';

  if (live)
    return serve(session, params, scratch.path, denoise);
  Settings settings;
  Sync sync;
  {
    auto descriptor = load(options.at("--scene"));
    auto arena = load(options.at("--arena"));
    Store store(descriptor, arena);
    settings = populate(*session.scene, store, scratch.path, sync);
    check_gpu_work(gpu_work_states(*session.device), settings.width, settings.height,
                   settings.samples);
    if (denoise)
      check_denoise(*session.scene, settings.width, settings.height, false);
    validate_display(settings.display);
    std::cout << "{\"root\":\"" << hex(store.root) << "\",\"revision\":" << store.revision
              << ",\"slabs\":" << store.entries.size() << "}\n";
  }
  if (validate)
    return 0;

  // AOV coverage is defined against an opaque world unless the caller
  // explicitly selects transparent film, regardless of source settings.
  if (aov_mode)
    settings.profile.transparent_film = transparent_film;
  // With the worker's opaque world, Cycles accumulates holdout coverage
  // in Combined transparency. An entity ID selects one instance, not its
  // shared geometry, so other copies remain visible.
  if (holdout)
    sync.target(options.at("--holdout-object")).node->set_use_holdout(true);
  settings.denoise = denoise;
  configure(*session.scene, settings, aov_mode ? &aovs : nullptr);
  if (baking) {
    auto *target = sync.target(options.at("--bake-object")).node;
    auto texels =
        bake(session, params, target, settings, options.at("--bake-type"), margin, exr, png);
    std::cout << "{\"texels\":" << texels << "}\n";
    return 0;
  }
  ExternalLease lease;
  if (leased) {
    auto &object = sync.target(options.at("--lease-object"));
    lease.attach(session, static_cast<ccl::Mesh *>(sync.shapes.at(object.mesh).node),
                 options.at("--lease"));
  }
  params.samples = settings.samples;
  BufferParams buffer;
  buffer.width = buffer.full_width = settings.width;
  buffer.height = buffer.full_height = settings.height;
  AovDriver *aov_result = nullptr;
  Combined *combined_result = nullptr;
  if (aov_mode) {
    auto driver = std::make_unique<AovDriver>(aovs, size_t(settings.width) * settings.height, holdout, depth_bg);
    aov_result = driver.get();
    session.set_output_driver(std::move(driver));
  } else {
    auto driver = std::make_unique<Combined>(size_t(settings.width) * settings.height);
    combined_result = driver.get();
    session.set_output_driver(std::move(driver));
  }
  session.reset(params, buffer);
  session.start();
  session.wait();
  if (session.progress.get_error())
    throw std::runtime_error(session.progress.get_error_message());
  require(!session.progress.get_cancel() && !session.device->have_error(),
          "incomplete Cycles render");
  if (aov_mode) {
    require(aov_result->complete(), "incomplete Cycles AOV render");
    if (leased)
      std::cout << lease.stats() << '\n';
    aov_result->write_exr(settings.width, settings.height, exr);
    if (!png.empty()) {
      write_images(aov_result->beauty_pixels(), settings.width, settings.height, settings.display,
                   std::string(), png);
    }
  } else {
    require(combined_result->complete, "incomplete Cycles render");
    if (leased)
      std::cout << lease.stats() << '\n';
    write_images(combined_result->pixels, settings.width, settings.height, settings.display, exr,
                 png);
  }
  checkpoint("rendered");
  return 0;
}
} // namespace ba

int main(int argc, char **argv)
{
  try {
    return ba::run(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << "ba-cycles-worker: " << e.what() << '\n';
    return 1;
  }
}
