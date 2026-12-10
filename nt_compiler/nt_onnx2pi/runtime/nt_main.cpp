// Test harness and camera demo for a model compiled by nt_onnx2pi.
//   ./model --check in.bin out.bin     one NCHW float32 input -> NCHW float32 output (used by `verify`)
//   ./model --bench 200 [--profile]    time the model on a random input (and each layer)
//   ffmpeg -f v4l2 -input_format mjpeg -video_size 640x480 -i /dev/video0 -f rawvideo -pix_fmt rgb24 -
//     | ./model --camera 640x480 [--frames N] [--save last.ppm]
//   ... | sudo ./model_led --camera 640x480 --matrix [--brightness 50]    (built with `make led`)
//   ./model --check in.bin out.bin --dump dir   also write every layer's output (debugging)
// Common option: --threads N (default 3, leaving one core for the LED refresh thread).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "model.h"
#include "nt_runtime.h"
#ifdef NT_LED
#include "led-matrix.h"
#endif

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static int usage() {
  std::fprintf(stderr, "usage: model [--threads N] (--check in.bin out.bin | --bench N | --camera WxH [--frames N] [--save f.ppm] [--matrix] [--brightness B] [--slowdown S])\n");
  return 2;
}

int main(int argc, char** argv) {
  int threads = 3, bench = 0, cam_w = 0, cam_h = 0, frames = 0, brightness = 50, slowdown = 4;
  bool matrix = false, profile = false;
  std::string check_in, check_out, save;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> const char* { if (i + 1 >= argc) { usage(); std::exit(2); } return argv[++i]; };
    if (a == "--threads") threads = std::atoi(next());
    else if (a == "--check") { check_in = next(); check_out = next(); }
    else if (a == "--bench") bench = std::atoi(next());
    else if (a == "--camera") { if (std::sscanf(next(), "%dx%d", &cam_w, &cam_h) != 2) return usage(); }
    else if (a == "--frames") frames = std::atoi(next());
    else if (a == "--save") save = next();
    else if (a == "--matrix") matrix = true;
    else if (a == "--brightness") brightness = std::atoi(next());
    else if (a == "--slowdown") slowdown = std::atoi(next());
    else if (a == "--dump") ntm::set_dump_dir(next());
    else if (a == "--profile") profile = true;
    else return usage();
  }
  ntm::init(threads);

  if (!check_in.empty()) {
    std::vector<float> x(ntm::IN_NUMEL), y(ntm::OUT_NUMEL);
    FILE* f = std::fopen(check_in.c_str(), "rb");
    if (!f || std::fread(x.data(), sizeof(float), x.size(), f) != x.size()) { std::fprintf(stderr, "cannot read %s\n", check_in.c_str()); return 1; }
    std::fclose(f);
    ntm::set_input_nchw(x.data());
    ntm::run();
    ntm::get_output_nchw(y.data());
    f = std::fopen(check_out.c_str(), "wb");
    if (!f || std::fwrite(y.data(), sizeof(float), y.size(), f) != y.size()) { std::fprintf(stderr, "cannot write %s\n", check_out.c_str()); return 1; }
    std::fclose(f);
    return 0;
  }

  if (bench > 0) {
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> U(0.f, 1.f);
    float* x = ntm::input();
    for (long i = 0; i < ntm::IN_NUMEL; ++i) x[i] = U(rng);
    for (int i = 0; i < 20; ++i) ntm::run();
    std::vector<double> t(bench);
    for (int i = 0; i < bench; ++i) { const double t0 = now_ms(); ntm::run(); t[i] = now_ms() - t0; }
    std::sort(t.begin(), t.end());
    if (profile) {
      std::vector<double> acc(ntm::profile_size(), 0.0);
      ntm::set_profile(acc.data());
      for (int i = 0; i < bench; ++i) ntm::run();
      ntm::set_profile(nullptr);
      double tot = 0;
      for (double v : acc) tot += v;
      for (int k = 0; k < ntm::profile_size(); ++k)
        std::printf("  %3d %6.3f ms %5.1f%%  %s\n", k, acc[k] / bench, 100 * acc[k] / tot, ntm::profile_name(k));
    }
    std::printf("%s: %d runs, %d threads: median %.3f ms, p90 %.3f ms, min %.3f ms -> %.1f inferences/s\n",
                ntm::NAME, bench, threads, t[bench / 2], t[bench * 9 / 10], t[0], 1000.0 / t[bench / 2]);
    return 0;
  }

  if (cam_w > 0) {
    if (ntm::IN_RANK != 4 || ntm::IN_SHAPE[1] != 3 || ntm::IN_SHAPE[2] != ntm::IN_SHAPE[3] || ntm::OUT_RANK != 4 || ntm::OUT_SHAPE[1] != 3) {
      std::fprintf(stderr, "camera mode needs a 1x3xRxR input and a 1x3xHxW output\n");
      return 1;
    }
    const int R = ntm::IN_SHAPE[2], OH = ntm::OUT_SHAPE[2], OW = ntm::OUT_SHAPE[3];
    std::vector<uint8_t> frame((size_t)cam_w * cam_h * 3), led((size_t)OH * OW * 3);
#ifdef NT_LED
    rgb_matrix::RGBMatrix* mat = nullptr;
    rgb_matrix::FrameCanvas* canvas = nullptr;
    if (matrix) {
      rgb_matrix::RGBMatrix::Options o;
      o.rows = 64; o.cols = 64; o.hardware_mapping = "adafruit-hat"; o.brightness = brightness;
      rgb_matrix::RuntimeOptions rt;
      rt.gpio_slowdown = slowdown;
      mat = rgb_matrix::RGBMatrix::CreateFromOptions(o, rt);
      if (!mat) { std::fprintf(stderr, "could not open the LED matrix (run with sudo)\n"); return 1; }
      canvas = mat->CreateFrameCanvas();
    }
#else
    if (matrix) { std::fprintf(stderr, "this binary was built without LED support; use `make led`\n"); return 1; }
    (void)brightness; (void)slowdown;
#endif
    double t_pre = 0, t_run = 0, t_post = 0, t_start = now_ms();
    int n = 0;
    while (std::fread(frame.data(), 1, frame.size(), stdin) == frame.size()) {
      const double t0 = now_ms();
      nt::preprocess_rgb8(frame.data(), cam_w, cam_h, ntm::input(), R, ntm::IN_NHWC);
      const double t1 = now_ms();
      ntm::run();
      const double t2 = now_ms();
      nt::postprocess_rgb8(ntm::output(), OH, OW, ntm::OUT_NHWC, led.data());
#ifdef NT_LED
      if (mat) {
        for (int y = 0; y < 64; ++y)
          for (int x = 0; x < 64; ++x) {
            const uint8_t* p = &led[((size_t)(y * OH / 64) * OW + x * OW / 64) * 3];
            canvas->SetPixel(x, y, p[0], p[1], p[2]);
          }
        canvas = mat->SwapOnVSync(canvas);
      }
#endif
      const double t3 = now_ms();
      t_pre += t1 - t0; t_run += t2 - t1; t_post += t3 - t2; ++n;
      if (n % 30 == 0) {
        std::fprintf(stderr, "%d frames: %.1f fps; per frame: preprocess %.2f ms, model %.2f ms, postprocess+display %.2f ms\n",
                     n, n * 1000.0 / (now_ms() - t_start), t_pre / n, t_run / n, t_post / n);
      }
      if (frames && n >= frames) break;
    }
    if (n) std::fprintf(stderr, "done: %d frames, %.1f fps; preprocess %.2f ms, model %.2f ms, postprocess+display %.2f ms\n",
                        n, n * 1000.0 / (now_ms() - t_start), t_pre / n, t_run / n, t_post / n);
    if (!save.empty() && n) {
      FILE* f = std::fopen(save.c_str(), "wb");
      std::fprintf(f, "P6\n%d %d\n255\n", OW, OH);
      std::fwrite(led.data(), 1, led.size(), f);
      std::fclose(f);
    }
#ifdef NT_LED
    if (mat) { mat->Clear(); delete mat; }
#endif
    return 0;
  }
  return usage();
}
