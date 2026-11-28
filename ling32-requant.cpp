// Surgical dense-tensor requantizer for inclusionAI/Ling-3.2-air (bailingmoe3)
// GGUF Q4_K_M shards targeting accemlcc/ling32-gufo-extension on AMD Strix Halo.
// Adapted from accemlcc/hy4-fastattn-requant.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <omp.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

extern "C" {
void dequantize_row_q8_0(const void* x, float* y, int64_t k);
void ggml_fp16_to_fp32_row(const uint16_t* x, float* y, int64_t n);
void quantize_row_q4_K_ref(const float* x, void* y, int64_t k);
void quantize_row_q5_K_ref(const float* x, void* y, int64_t k);
void quantize_row_q6_K_ref(const float* x, void* y, int64_t k);
void quantize_row_q8_0_ref(const float* x, void* y, int64_t k);
size_t quantize_q4_K(const float* src, void* dst, int64_t nrows,
                     int64_t n_per_row, const float* imatrix);
size_t quantize_q5_K(const float* src, void* dst, int64_t nrows,
                     int64_t n_per_row, const float* imatrix);
size_t quantize_q6_K(const float* src, void* dst, int64_t nrows,
                     int64_t n_per_row, const float* imatrix);
size_t quantize_q8_0(const float* src, void* dst, int64_t nrows,
                     int64_t n_per_row, const float* imatrix);
void dequantize_row_q4_K(const void* x, float* y, int64_t k);
void dequantize_row_q5_K(const void* x, float* y, int64_t k);
void dequantize_row_q6_K(const void* x, float* y, int64_t k);
}

enum GgmlType : uint32_t {
  T_F32 = 0,
  T_F16 = 1,
  T_Q4_0 = 2,
  T_Q8_0 = 8,
  T_Q4_K = 12,
  T_Q5_K = 13,
  T_Q6_K = 14,
  T_BF16 = 30
};

enum class Preset {
  Q6Q6,  // All 350 trunk dense Q8_0 projections -> Q6_K (default)
  Q5Q6,  // KDA attn_{q,k,v,output} + shexp -> Q5_K; MLA + ssm_{f,g}_a + dense FFN -> Q6_K
  Q4Q6   // All KDA (attn_{q,k,v,output} + ssm_{f,g}_a) + shexp -> Q4_K; MLA + dense FFN -> Q6_K
};

static const char* preset_name(Preset p) {
  switch (p) {
    case Preset::Q6Q6: return "q6q6";
    case Preset::Q5Q6: return "q5q6";
    case Preset::Q4Q6: return "q4q6";
  }
  return "unknown";
}

static uint64_t type_block_bytes(uint32_t t) {
  switch (t) {
    case T_F32: return 4;
    case T_F16: case T_BF16: return 2;
    case T_Q4_0: return 18;
    case T_Q8_0: return 34;
    case T_Q4_K: return 144;
    case T_Q5_K: return 176;
    case T_Q6_K: return 210;
    default: fprintf(stderr, "Unsupported ggml type %u\n", t); exit(2);
  }
}

static uint64_t type_block_elems(uint32_t t) {
  switch (t) {
    case T_F32: case T_F16: case T_BF16: return 1;
    case T_Q4_0: case T_Q8_0: return 32;
    case T_Q4_K: case T_Q5_K: case T_Q6_K: return 256;
    default: exit(2);
  }
}

struct TensorInfo {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t old_type;
  uint32_t new_type;
  uint64_t old_offset;
  uint64_t new_offset;
  uint64_t old_bytes;
  uint64_t new_bytes;
};

static uint64_t align_up(uint64_t v, uint64_t a) {
  return (v + a - 1) / a * a;
}

static bool write_all(int fd, const void* buf, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  while (len > 0) {
    ssize_t w = write(fd, p, len > (1u << 30) ? (1u << 30) : len);
    if (w <= 0) { perror("write"); return false; }
    p += w;
    len -= static_cast<size_t>(w);
  }
  return true;
}

static uint32_t target_type(const std::string& name, uint32_t old_type,
                            Preset preset) {
  if (old_type != T_Q8_0) return old_type;
  if (name.rfind("blk.", 0) != 0) return old_type;
  size_t dot = name.find('.', 4);
  if (dot == std::string::npos) return old_type;
  int layer = std::stoi(name.substr(4, dot - 4));
  if (layer >= 42) return old_type;  // leave embedded MTP blk.42 untouched
  std::string suf = name.substr(dot + 1);

  const bool is_mla = (layer % 6 == 5);  // MLA trunk layers: 5, 11, 17, 23, 29, 35, 41
  const bool is_kda_qkvo =
      !is_mla && (suf == "attn_q.weight" || suf == "attn_k.weight" ||
                  suf == "attn_v.weight" || suf == "attn_output.weight");
  const bool is_kda_gates =
      !is_mla && (suf == "ssm_f_a.weight" || suf == "ssm_g_a.weight");
  const bool is_mla_qo =
      is_mla && (suf == "attn_q.weight" || suf == "attn_output.weight");
  const bool is_shexp =
      (suf == "ffn_gate_shexp.weight" || suf == "ffn_up_shexp.weight" ||
       suf == "ffn_down_shexp.weight");
  const bool is_dense_ffn =
      (suf == "ffn_gate.weight" || suf == "ffn_up.weight" ||
       suf == "ffn_down.weight");

  if (!is_kda_qkvo && !is_kda_gates && !is_mla_qo && !is_shexp &&
      !is_dense_ffn) {
    // Keep attn_k_b, attn_v_b, attn_kv_a_mqa, routed MoE experts, norms untouched.
    return old_type;
  }

  switch (preset) {
    case Preset::Q6Q6:
      return T_Q6_K;
    case Preset::Q5Q6:
      return (is_kda_qkvo || is_shexp) ? T_Q5_K : T_Q6_K;
    case Preset::Q4Q6:
      return (is_kda_qkvo || is_kda_gates || is_shexp) ? T_Q4_K : T_Q6_K;
  }
  return old_type;
}

static bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() &&
         s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static std::unordered_map<std::string, std::vector<float>> load_imatrix_gguf(
    const char* path) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) { perror("open imatrix"); exit(1); }
  struct stat st{};
  if (fstat(fd, &st) != 0) { perror("fstat imatrix"); exit(1); }
  size_t fsize = static_cast<size_t>(st.st_size);
  const uint8_t* base = static_cast<const uint8_t*>(
      mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0));
  if (base == MAP_FAILED) { perror("mmap imatrix"); exit(1); }
  if (fsize < 24 || memcmp(base, "GGUF", 4) != 0) {
    fprintf(stderr, "Bad imatrix GGUF magic: %s\n", path);
    exit(1);
  }
  size_t cur = 4;
  auto rd = [&](void* dst, size_t n) { memcpy(dst, base + cur, n); cur += n; };
  auto rd_u32 = [&]() { uint32_t v; rd(&v, 4); return v; };
  auto rd_u64 = [&]() { uint64_t v; rd(&v, 8); return v; };
  auto rd_str = [&]() {
    uint64_t n = rd_u64();
    std::string s(reinterpret_cast<const char*>(base + cur), n);
    cur += n;
    return s;
  };
  auto skip_val = [&](uint32_t t, auto& self) -> void {
    switch (t) {
      case 0: case 1: case 7: cur += 1; break;
      case 2: case 3: cur += 2; break;
      case 4: case 5: case 6: cur += 4; break;
      case 10: case 11: case 12: cur += 8; break;
      case 8: { uint64_t n = rd_u64(); cur += n; break; }
      case 9: {
        uint32_t et = rd_u32();
        uint64_t cnt = rd_u64();
        for (uint64_t i = 0; i < cnt; ++i) self(et, self);
        break;
      }
      default: fprintf(stderr, "Unknown imatrix kv type %u\n", t); exit(2);
    }
  };
  (void)rd_u32();
  uint64_t n_tensors = rd_u64();
  uint64_t n_kv = rd_u64();
  uint64_t alignment = 32;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string k = rd_str();
    uint32_t t = rd_u32();
    if (k == "general.alignment" && t == 4) alignment = rd_u32();
    else skip_val(t, skip_val);
  }
  struct Raw { uint64_t nelem = 0; uint32_t type = 0; uint64_t offset = 0; };
  std::unordered_map<std::string, Raw> s2_map, ct_map;
  for (uint64_t i = 0; i < n_tensors; ++i) {
    std::string name = rd_str();
    uint32_t nd = rd_u32();
    uint64_t nelem = 1;
    for (uint32_t d = 0; d < nd; ++d) nelem *= rd_u64();
    uint32_t ty = rd_u32();
    uint64_t off = rd_u64();
    if (ends_with(name, ".in_sum2")) s2_map[name.substr(0, name.size() - 8)] = {nelem, ty, off};
    else if (ends_with(name, ".counts")) ct_map[name.substr(0, name.size() - 7)] = {nelem, ty, off};
  }
  size_t data_start = align_up(cur, alignment);
  std::unordered_map<std::string, std::vector<float>> out;
  for (const auto& kv : s2_map) {
    auto cit = ct_map.find(kv.first);
    if (cit == ct_map.end()) continue;
    const auto& s2 = kv.second;
    const auto& ct = cit->second;
    if (s2.type != T_F32 || ct.type != T_F32 || ct.nelem == 0 || (s2.nelem % ct.nelem) != 0) continue;
    const float* sp = reinterpret_cast<const float*>(base + data_start + s2.offset);
    const float* cp = reinterpret_cast<const float*>(base + data_start + ct.offset);
    uint64_t ne0 = s2.nelem / ct.nelem;
    std::vector<float> e(s2.nelem);
    for (uint64_t j = 0; j < ct.nelem; ++j) {
      float cnt = static_cast<float>(std::lround(cp[j]));
      for (uint64_t i = 0; i < ne0; ++i)
        e[j * ne0 + i] = cnt > 0.0f ? sp[j * ne0 + i] / cnt : 1.0f;
    }
    out.emplace(kv.first, std::move(e));
  }
  munmap(const_cast<uint8_t*>(base), fsize);
  close(fd);
  printf("Loaded imatrix GGUF %s: %zu tensor entries\n", path, out.size());
  return out;
}

static void self_test() {
  const int64_t k = 2560;
  std::vector<float> orig(k), dec(k), imat(k);
  for (int64_t i = 0; i < k; ++i) {
    orig[i] = std::sin(i * 0.013f) * 0.5f;
    imat[i] = 1.0f + 10.0f * (i % 17 == 0 ? 1.0f : 0.0f);
  }
  std::vector<uint8_t> q8(k / 32 * 34), q4k(k / 256 * 144),
      q5k(k / 256 * 176), q6k(k / 256 * 210);
  double norm = 0;
  for (int64_t i = 0; i < k; ++i) norm += orig[i] * orig[i];

  auto rms = [&](const std::vector<float>& v) {
    double e = 0;
    for (int64_t i = 0; i < k; ++i) { double d = orig[i] - v[i]; e += d * d; }
    return std::sqrt(e / norm);
  };

  quantize_q8_0(orig.data(), q8.data(), 1, k, nullptr);
  dequantize_row_q8_0(q8.data(), dec.data(), k);
  double e8 = rms(dec);

  quantize_row_q6_K_ref(dec.data(), q6k.data(), k);
  dequantize_row_q6_K(q6k.data(), dec.data(), k);
  double e6_plain = rms(dec);

  dequantize_row_q8_0(q8.data(), dec.data(), k);
  quantize_row_q5_K_ref(dec.data(), q5k.data(), k);
  dequantize_row_q5_K(q5k.data(), dec.data(), k);
  double e5_plain = rms(dec);

  dequantize_row_q8_0(q8.data(), dec.data(), k);
  quantize_row_q4_K_ref(dec.data(), q4k.data(), k);
  dequantize_row_q4_K(q4k.data(), dec.data(), k);
  double e4_plain = rms(dec);

  dequantize_row_q8_0(q8.data(), dec.data(), k);
  quantize_q6_K(dec.data(), q6k.data(), 1, k, imat.data());
  dequantize_row_q6_K(q6k.data(), dec.data(), k);
  double e6_imat = rms(dec);

  dequantize_row_q8_0(q8.data(), dec.data(), k);
  quantize_q5_K(dec.data(), q5k.data(), 1, k, imat.data());
  dequantize_row_q5_K(q5k.data(), dec.data(), k);
  double e5_imat = rms(dec);

  dequantize_row_q8_0(q8.data(), dec.data(), k);
  quantize_q4_K(dec.data(), q4k.data(), 1, k, imat.data());
  dequantize_row_q4_K(q4k.data(), dec.data(), k);
  double e4_imat = rms(dec);

  printf("SELF_TEST OK: rel_rms Q8_0=%.5f | plain Q6_K=%.5f Q5_K=%.5f Q4_K=%.5f | imatrix Q6_K=%.5f Q5_K=%.5f Q4_K=%.5f\n",
         e8, e6_plain, e5_plain, e4_plain, e6_imat, e5_imat, e4_imat);
}

static void print_usage(const char* prog) {
  fprintf(stderr,
          "Usage: %s [--preset q6q6|q5q6|q4q6] [--imatrix FILE.gguf] IN.gguf OUT.gguf\n"
          "       %s --test\n"
          "\n"
          "Presets (350 trunk dense Q8_0 projections across shards 1 & 2):\n"
          "  q6q6  (default) All 350 dense projections -> Q6_K (lowest KLD, full MTP acceptance)\n"
          "  q5q6  KDA attn_{q,k,v,output} + shexp -> Q5_K; MLA + ssm_{f,g}_a + dense FFN -> Q6_K\n"
          "  q4q6  All KDA (attn_{q,k,v,output} + ssm_{f,g}_a) + shexp -> Q4_K; MLA + dense FFN -> Q6_K\n",
          prog, prog);
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--test") { self_test(); return 0; }
  if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
    print_usage(argv[0]);
    return 0;
  }

  Preset preset = Preset::Q6Q6;
  const char* imatrix_path = nullptr;
  std::vector<const char*> pos;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
    else if (a == "--imatrix" && i + 1 < argc) imatrix_path = argv[++i];
    else if (a == "--preset" && i + 1 < argc) {
      std::string p = argv[++i];
      if (p == "q6q6") preset = Preset::Q6Q6;
      else if (p == "q5q6") preset = Preset::Q5Q6;
      else if (p == "q4q6") preset = Preset::Q4Q6;
      else {
        fprintf(stderr, "Unknown preset: %s (expected q6q6|q5q6|q4q6)\n", p.c_str());
        return 1;
      }
    } else {
      pos.push_back(argv[i]);
    }
  }
  if (pos.size() != 2) { print_usage(argv[0]); return 1; }

  std::unordered_map<std::string, std::vector<float>> imatrix_map;
  if (imatrix_path) imatrix_map = load_imatrix_gguf(imatrix_path);

  int in_fd = open(pos[0], O_RDONLY);
  if (in_fd < 0) { perror("open in"); return 1; }
  struct stat st{};
  if (fstat(in_fd, &st) != 0) { perror("fstat"); return 1; }
  size_t file_size = static_cast<size_t>(st.st_size);
  const uint8_t* base = static_cast<const uint8_t*>(
      mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, in_fd, 0));
  if (base == MAP_FAILED) { perror("mmap"); return 1; }

  size_t cur = 0;
  auto rd = [&](void* dst, size_t n) { memcpy(dst, base + cur, n); cur += n; };
  auto rd_u32 = [&]() { uint32_t v; rd(&v, 4); return v; };
  auto rd_u64 = [&]() { uint64_t v; rd(&v, 8); return v; };
  auto rd_str = [&]() {
    uint64_t n = rd_u64();
    std::string s(reinterpret_cast<const char*>(base + cur), n);
    cur += n;
    return s;
  };
  auto skip_val = [&](uint32_t t, auto& self) -> void {
    switch (t) {
      case 0: case 1: case 7: cur += 1; break;
      case 2: case 3: cur += 2; break;
      case 4: case 5: case 6: cur += 4; break;
      case 10: case 11: case 12: cur += 8; break;
      case 8: { uint64_t n = rd_u64(); cur += n; break; }
      case 9: {
        uint32_t et = rd_u32();
        uint64_t cnt = rd_u64();
        for (uint64_t i = 0; i < cnt; ++i) self(et, self);
        break;
      }
      default: fprintf(stderr, "Unknown GGUF kv type %u\n", t); exit(2);
    }
  };

  if (memcmp(base, "GGUF", 4) != 0) { fprintf(stderr, "Bad magic\n"); return 1; }
  cur = 4;
  uint32_t ver = rd_u32();
  uint64_t n_tensors = rd_u64();
  uint64_t n_kv = rd_u64();
  uint64_t alignment = 32;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string k = rd_str();
    uint32_t t = rd_u32();
    if (k == "general.alignment" && t == 4) alignment = rd_u32();
    else skip_val(t, skip_val);
  }
  size_t kv_end = cur;

  std::vector<TensorInfo> tensors(n_tensors);
  uint64_t new_off = 0, total_old = 0, total_new = 0, n_changed = 0;
  uint64_t n_imat_used = 0, n_imat_missing = 0;
  for (uint64_t i = 0; i < n_tensors; ++i) {
    auto& ti = tensors[i];
    ti.name = rd_str();
    uint32_t nd = rd_u32();
    ti.dims.resize(nd);
    uint64_t nelem = 1;
    for (uint32_t d = 0; d < nd; ++d) { ti.dims[d] = rd_u64(); nelem *= ti.dims[d]; }
    ti.old_type = rd_u32();
    ti.old_offset = rd_u64();
    ti.new_type = target_type(ti.name, ti.old_type, preset);
    ti.old_bytes = nelem / type_block_elems(ti.old_type) * type_block_bytes(ti.old_type);
    ti.new_bytes = nelem / type_block_elems(ti.new_type) * type_block_bytes(ti.new_type);
    new_off = align_up(new_off, alignment);
    ti.new_offset = new_off;
    new_off += ti.new_bytes;
    total_old += ti.old_bytes;
    total_new += ti.new_bytes;
    if (ti.new_type != ti.old_type) ++n_changed;
  }
  size_t old_data_start = align_up(cur, alignment);
  printf("GGUF v%u [preset=%s%s]: %lu tensors, %lu requantized, payload %.2f GB -> %.2f GB (delta -%.2f GB)\n",
         ver, preset_name(preset), imatrix_path ? "+imatrix" : "",
         (unsigned long)n_tensors, (unsigned long)n_changed,
         total_old / 1e9, total_new / 1e9, (total_old - total_new) / 1e9);

  std::vector<uint8_t> header;
  header.reserve(old_data_start);
  header.insert(header.end(), base, base + kv_end);
  auto app = [&](const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    header.insert(header.end(), b, b + n);
  };
  for (const auto& ti : tensors) {
    uint64_t nlen = ti.name.size();
    app(&nlen, 8);
    app(ti.name.data(), nlen);
    uint32_t nd = static_cast<uint32_t>(ti.dims.size());
    app(&nd, 4);
    for (uint64_t d : ti.dims) app(&d, 8);
    app(&ti.new_type, 4);
    app(&ti.new_offset, 8);
  }
  size_t new_data_start = align_up(header.size(), alignment);
  header.resize(new_data_start, 0);

  int out_fd = open(pos[1], O_CREAT | O_WRONLY | O_TRUNC, 0644);
  if (out_fd < 0) { perror("open out"); return 1; }
  if (!write_all(out_fd, header.data(), header.size())) return 1;

  uint64_t written_rel = 0;
  std::vector<uint8_t> zeros(alignment, 0);
  for (uint64_t idx = 0; idx < n_tensors; ++idx) {
    const auto& ti = tensors[idx];
    if (ti.new_offset > written_rel) {
      size_t pad = ti.new_offset - written_rel;
      if (!write_all(out_fd, zeros.data(), pad)) return 1;
      written_rel += pad;
    }
    const uint8_t* src = base + old_data_start + ti.old_offset;
    if (ti.new_type == ti.old_type) {
      if (!write_all(out_fd, src, ti.old_bytes)) return 1;
    } else {
      int64_t k = static_cast<int64_t>(ti.dims[0]);
      int64_t nrows = 1;
      for (size_t d = 1; d < ti.dims.size(); ++d) nrows *= static_cast<int64_t>(ti.dims[d]);
      size_t src_row_bytes = static_cast<size_t>(k) / type_block_elems(ti.old_type) * type_block_bytes(ti.old_type);
      size_t dst_row_bytes = static_cast<size_t>(k) / type_block_elems(ti.new_type) * type_block_bytes(ti.new_type);

      const float* imat_ptr = nullptr;
      if (imatrix_path) {
        auto it = imatrix_map.find(ti.name);
        if (it != imatrix_map.end() && static_cast<int64_t>(it->second.size()) == k) {
          imat_ptr = it->second.data();
          ++n_imat_used;
        } else {
          ++n_imat_missing;
          fprintf(stderr, "WARN: no matching imatrix for %s (k=%lld, found=%zu)\n",
                  ti.name.c_str(), (long long)k, it != imatrix_map.end() ? it->second.size() : 0);
        }
      }

      std::vector<uint8_t> out_buf(ti.new_bytes);
#pragma omp parallel
      {
        std::vector<float> frow(static_cast<size_t>(k));
#pragma omp for schedule(static)
        for (int64_t r = 0; r < nrows; ++r) {
          const uint8_t* srow = src + static_cast<size_t>(r) * src_row_bytes;
          uint8_t* drow = out_buf.data() + static_cast<size_t>(r) * dst_row_bytes;
          if (ti.old_type == T_Q8_0) {
            dequantize_row_q8_0(srow, frow.data(), k);
          } else if (ti.old_type == T_F16) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const uint16_t*>(srow), frow.data(), k);
          }
          if (ti.new_type == T_Q4_K) {
            if (imat_ptr) quantize_q4_K(frow.data(), drow, 1, k, imat_ptr);
            else quantize_row_q4_K_ref(frow.data(), drow, k);
          } else if (ti.new_type == T_Q5_K) {
            if (imat_ptr) quantize_q5_K(frow.data(), drow, 1, k, imat_ptr);
            else quantize_row_q5_K_ref(frow.data(), drow, k);
          } else if (ti.new_type == T_Q6_K) {
            if (imat_ptr) quantize_q6_K(frow.data(), drow, 1, k, imat_ptr);
            else quantize_row_q6_K_ref(frow.data(), drow, k);
          }
        }
      }
      if (!write_all(out_fd, out_buf.data(), out_buf.size())) return 1;
    }
    written_rel += ti.new_bytes;
  }
  close(out_fd);
  munmap(const_cast<uint8_t*>(base), file_size);
  close(in_fd);
  if (imatrix_path) {
    printf("imatrix coverage: %lu/%lu requantized tensors matched (%lu missing)\n",
           (unsigned long)n_imat_used, (unsigned long)n_changed, (unsigned long)n_imat_missing);
  }
  printf("DONE: %s (%.2f GB)\n", pos[1], (new_data_start + written_rel) / 1e9);
  return 0;
}
