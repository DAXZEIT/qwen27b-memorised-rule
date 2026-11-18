// P1 activation patching: residual stream (l_out-L) record / overwrite, incremental decode (1 token per call).
// Separate binary: the qualified observational capture CLI (../capture-prototype) is NOT modified.
// One model load, a fresh context per job. Inference only: no weight write, no adapter, no cvec, no MTP.
//
// Jobs file, one job per line (# comments allowed), whitespace separated:
//   <id> <prompt_file> <hook:0|1> <record:0|1> <save:0|1> <donor_id|-> <spec|->
//   spec = comma list of L:P items; L and P are N, A-B (inclusive) or * (all). Example: 0-63:49,12:*
//   hook=1 installs the callback that asks EVERY l_out-L (uniform split regime for all hooked jobs).
//   record=1 keeps this job's l_out at every (layer, position) in memory (usable as donor by later jobs).
//   save=1 also writes them to <job>/l_out.f32 (layer-major [64][N][n_embd] float32).
//   Patching writes donor[L][P] into l_out-L of the recipient at position P (same token count required).
//   Optional 8th field: <direction.f32>@<A-B> = project the unit direction out of every residual write (attn_output /
//   linear_attn_out = wo / ssm_out output, and ffn_out = ffn_down output) of layers A..B at every position. This is the
//   runtime equivalent of orthogonalizing those output matrices; no weight is modified.
//   Optional 9th field: 1 = write nll.f32 (teacher-forced log p of each next prompt token, positions 0..N-2).
//   Optional 10th/11th fields: <gen_cap> <seed> = after the prompt, sample up to gen_cap tokens with the qualified CLI chain
//   (top_k 20 -> top_p 0.95/keep1 -> min_p 0/keep1 -> temp 1 -> dist(seed)), decoding each non-EOG token 1 by 1 (the hook,
//   hence the ablation, stays active on generated positions). Writes sampled.i32 (incl. a final EOG) and generated.txt.
//   logits.f32 stays the prompt-end distribution. Generation forbids record/donor.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
static const int NL = 64;

static std::string quote(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += char(c); }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += char(c);
    }
    return o + "\"";
}
static std::string read_file(const fs::path & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    std::stringstream ss; ss << f.rdbuf(); return ss.str();
}
static void save_bytes(const fs::path & p, const void * d, size_t n) {
    std::ofstream f(p, std::ios::binary); f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(static_cast<const char *>(d), std::streamsize(n));
}

struct Job { std::string id; fs::path prompt; bool hook, record, save; std::string donor, spec, ablate = "-"; bool nll = false;
             int gen = 0; long long seed = -1; };
static std::string token_piece(const llama_vocab * vocab, llama_token id) {
    char probe = 0; int32_t n = llama_token_to_piece(vocab, id, &probe, 0, 0, true);
    if (n == INT32_MIN) throw std::runtime_error("piece size overflow");
    if (n < 0) n = -n;
    std::string piece(size_t(n), '\0');
    if (n > 0 && llama_token_to_piece(vocab, id, piece.data(), n, 0, true) != n) throw std::runtime_error("inconsistent piece length");
    return piece;
}

static std::vector<int> range(const std::string & s, int n) {
    std::vector<int> v;
    if (s == "*") { for (int i = 0; i < n; ++i) v.push_back(i); return v; }
    auto d = s.find('-');
    int a = std::stoi(s.substr(0, d)), b = d == std::string::npos ? a : std::stoi(s.substr(d + 1));
    if (a < 0 || b < a || b >= n) throw std::runtime_error("range out of bounds: " + s);
    for (int i = a; i <= b; ++i) v.push_back(i);
    return v;
}
static std::set<std::pair<int, int>> parse_spec(const std::string & spec, int n_tok) {
    std::set<std::pair<int, int>> out;
    if (spec == "-") return out;
    std::stringstream ss(spec); std::string item;
    while (std::getline(ss, item, ',')) {
        auto c = item.find(':');
        if (c == std::string::npos) throw std::runtime_error("bad spec item " + item);
        for (int l : range(item.substr(0, c), NL)) for (int p : range(item.substr(c + 1), n_tok)) out.insert({l, p});
    }
    return out;
}

struct Hook {
    int64_t n_embd = 0, pos = -1, n_tok = 0;
    bool record = false, failed = false;
    std::string error;
    std::vector<float> * rec = nullptr;          // [NL][n_tok][n_embd]
    const std::vector<float> * donor = nullptr;  // same layout
    std::set<std::pair<int, int>> spec;
    uint64_t seen = 0, writes = 0, seen_sub = 0, abl_writes = 0;
    std::vector<float> buf;
    const std::vector<float> * dir = nullptr;    // unit direction [n_embd]
    std::set<int> abl_layers;                    // project dir out of the residual writes of these layers
    // kind 0 = l_out (residual after layer); 1 = attn_output / linear_attn_out (attention or DeltaNet output projection,
    // i.e. wo / ssm_out output); 2 = ffn_out (ffn_down output). Kinds 1-2 are the only residual writes of a layer.
    static int layer_of(const char * name, int & kind) {
        static const char * P[] = {"l_out-", "attn_output-", "linear_attn_out-", "ffn_out-"};
        static const int K[] = {0, 1, 1, 2};
        for (int i = 0; i < 4; ++i) {
            const size_t n = std::strlen(P[i]);
            if (std::strncmp(name, P[i], n) != 0) continue;
            char * end = nullptr; long l = std::strtol(name + n, &end, 10);
            if (end && *end == 0 && l >= 0 && l < NL) {
                // qwen35: full attention every 4th layer ((l+1)%4==0). In DeltaNet layers the delta-net kernel also names its
                // internal output "attn_output-l" (not a residual write): only accept attn_output on full-attention layers.
                if (i == 1 && (l + 1) % 4 != 0) return -1;
                if (i == 2 && (l + 1) % 4 == 0) throw std::runtime_error("linear_attn_out on a full-attention layer");
                kind = K[i]; return int(l);
            }
        }
        return -1;
    }
    bool cb(ggml_tensor * t, bool ask) noexcept {
        try {
            int kind = -1;
            const int l = layer_of(t->name, kind);
            if (l < 0 || failed) return ask ? false : true;
            if (ask) return true;  // uniform regime: every l_out and every residual write of every token is a split point
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != n_embd || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1)
                throw std::runtime_error(std::string("unexpected layout for ") + t->name);
            if (kind != 0) {
                ++seen_sub;
                if (abl_layers.count(l)) {
                    buf.resize(size_t(n_embd));
                    ggml_backend_tensor_get(t, buf.data(), 0, size_t(n_embd) * 4);
                    double dot = 0; for (int64_t i = 0; i < n_embd; ++i) dot += double(buf[i]) * double((*dir)[i]);
                    for (int64_t i = 0; i < n_embd; ++i) buf[i] = float(double(buf[i]) - dot * double((*dir)[i]));
                    ggml_backend_tensor_set(t, buf.data(), 0, size_t(n_embd) * 4);
                    ++abl_writes;
                }
                return true;
            }
            ++seen;
            const size_t off = (size_t(l) * size_t(n_tok) + size_t(pos)) * size_t(n_embd);
            if (record) ggml_backend_tensor_get(t, rec->data() + off, 0, size_t(n_embd) * 4);
            if (spec.count({l, int(pos)})) {
                ggml_backend_tensor_set(t, donor->data() + off, 0, size_t(n_embd) * 4);
                ++writes;
            }
            return true;
        } catch (const std::exception & e) { failed = true; error = e.what(); return true; }
        catch (...) { failed = true; error = "unknown"; return true; }
    }
};
static bool cb_eval(ggml_tensor * t, bool ask, void * ud) { return static_cast<Hook *>(ud)->cb(t, ask); }

int main(int argc, char ** argv) {
    try {
        std::map<std::string, std::string> a;
        for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
        if (!a.count("--model") || !a.count("--jobs") || !a.count("--output-dir"))
            throw std::runtime_error("usage: patch --model M --jobs FILE --output-dir NEW [--gpu-layers 99] [--threads 4] [--ctx-size 4096]");
        const int ngl = a.count("--gpu-layers") ? std::stoi(a["--gpu-layers"]) : 99;
        const int thr = a.count("--threads") ? std::stoi(a["--threads"]) : 4;
        const int nctx = a.count("--ctx-size") ? std::stoi(a["--ctx-size"]) : 4096;
        const fs::path out = a["--output-dir"];
        std::vector<Job> jobs;
        {
            std::ifstream jf(a["--jobs"]); std::string line;
            if (!jf) throw std::runtime_error("cannot open jobs");
            std::set<std::string> ids;
            while (std::getline(jf, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::stringstream ss(line); Job j; int h, r, s;
                if (!(ss >> j.id >> j.prompt >> h >> r >> s >> j.donor >> j.spec)) throw std::runtime_error("bad job line: " + line);
                j.hook = h; j.record = r; j.save = s;
                std::string ab, nl;
                if (ss >> ab) j.ablate = ab;                   // optional: <direction.f32>@<layers A-B> or -
                if (ss >> nl) j.nll = nl == "1";               // optional: 1 = write nll.f32 (teacher-forced lp of each next token)
                if (ss >> nl) { j.gen = std::stoi(nl); if (!(ss >> j.seed)) throw std::runtime_error("gen without seed: " + line); }
                if (ss >> nl) throw std::runtime_error("too many fields: " + line);
                if (j.gen < 0 || j.gen > 2048 || (j.gen > 0 && (j.seed < 0 || j.seed >= 4294967295LL)))
                    throw std::runtime_error("bad gen/seed: " + j.id);
                if (j.gen > 0 && (j.record || j.donor != "-")) throw std::runtime_error("generation forbids record/donor: " + j.id);
                if (j.ablate != "-" && !j.hook) throw std::runtime_error("ablate needs hook=1: " + j.id);
                if (!ids.insert(j.id).second) throw std::runtime_error("duplicate job id " + j.id);
                if (j.donor != "-" && !ids.count(j.donor)) throw std::runtime_error("donor must precede: " + j.id);
                if ((j.record || j.spec != "-") && !j.hook) throw std::runtime_error("record/patch need hook=1: " + j.id);
                if (j.spec != "-" && j.donor == "-") throw std::runtime_error("spec without donor: " + j.id);
                jobs.push_back(j);
            }
        }
        if (!fs::create_directory(out)) throw std::runtime_error("output dir exists; refuse overwrite");
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = ngl; mp.load_mtp = false; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(a["--model"].c_str(), mp), llama_model_free);
        if (!model) throw std::runtime_error("model load failed");
        char arch[64]{}; llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof arch);
        if (std::string(arch) != "qwen35" || llama_model_n_layer(model.get()) != NL) throw std::runtime_error("need qwen35 / 64 layers");
        const int64_t n_embd = llama_model_n_embd(model.get());
        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        const int n_vocab = llama_vocab_n_tokens(vocab);
        std::map<std::string, std::vector<float>> records;
        std::map<std::string, std::vector<llama_token>> rec_tokens;
        std::ofstream summary(out / "jobs.jsonl"); summary.exceptions(std::ios::badbit | std::ios::failbit);
        for (const Job & j : jobs) {
            const auto t0 = std::chrono::steady_clock::now();
            const std::string prompt = read_file(j.prompt);
            int32_t n = -llama_tokenize(vocab, prompt.data(), int32_t(prompt.size()), nullptr, 0, false, true);
            std::vector<llama_token> tok(static_cast<size_t>(n > 0 ? n : 0));
            if (n < 1 || n + j.gen > nctx || llama_tokenize(vocab, prompt.data(), int32_t(prompt.size()), tok.data(), n, false, true) != n)
                throw std::runtime_error("tokenize failed " + j.id);
            Hook hk; hk.n_embd = n_embd; hk.n_tok = n; hk.record = j.record;
            if (j.record) { records[j.id].assign(size_t(NL) * size_t(n) * size_t(n_embd), NAN); hk.rec = &records[j.id]; rec_tokens[j.id] = tok; }
            if (j.donor != "-") {
                if (!records.count(j.donor)) throw std::runtime_error("donor not recorded: " + j.donor);
                if (rec_tokens[j.donor].size() != tok.size()) throw std::runtime_error("donor/recipient token count differ: " + j.id);
                hk.donor = &records[j.donor];
                hk.spec = parse_spec(j.spec, n);
            }
            std::vector<float> direction;
            if (j.ablate != "-") {
                const auto at = j.ablate.rfind('@');
                if (at == std::string::npos) throw std::runtime_error("bad ablate " + j.id);
                const std::string raw = read_file(j.ablate.substr(0, at));
                if (raw.size() != size_t(n_embd) * 4) throw std::runtime_error("direction size " + j.id);
                direction.resize(size_t(n_embd)); std::memcpy(direction.data(), raw.data(), raw.size());
                double nrm = 0; for (float v : direction) nrm += double(v) * v;
                if (std::fabs(std::sqrt(nrm) - 1.0) > 1e-4) throw std::runtime_error("direction not unit " + j.id);
                for (int l : range(j.ablate.substr(at + 1), NL)) hk.abl_layers.insert(l);
                hk.dir = &direction;
            }
            std::vector<float> nll;
            auto cp = llama_context_default_params();
            cp.n_ctx = uint32_t(nctx); cp.n_batch = cp.n_ubatch = 1; cp.n_seq_max = 1; cp.n_rs_seq = 0;
            cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; cp.type_k = cp.type_v = GGML_TYPE_F16;
            cp.n_threads = cp.n_threads_batch = thr; cp.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT; cp.ctx_other = nullptr;
            cp.embeddings = false; cp.samplers = nullptr; cp.n_samplers = 0;
            cp.cb_eval = j.hook ? cb_eval : nullptr; cp.cb_eval_user_data = j.hook ? &hk : nullptr;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
            if (!ctx) throw std::runtime_error("context failed " + j.id);
            llama_batch b = llama_batch_init(1, 0, 1);
            for (int p = 0; p < n; ++p) {
                b.n_tokens = 1; b.token[0] = tok[size_t(p)]; b.pos[0] = p; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1;
                hk.pos = p;
                const int rc = llama_decode(ctx.get(), b); llama_synchronize(ctx.get());
                if (rc != 0) { llama_batch_free(b); throw std::runtime_error("decode rc " + std::to_string(rc) + " " + j.id); }
                if (hk.failed) { llama_batch_free(b); throw std::runtime_error("hook failed " + j.id + ": " + hk.error); }
                if (j.nll && p + 1 < n) {
                    const float * lg = llama_get_logits_ith(ctx.get(), -1);
                    double m = lg[0]; for (int i = 1; i < n_vocab; ++i) m = std::max(m, double(lg[i]));
                    double z = 0; for (int i = 0; i < n_vocab; ++i) z += std::exp(double(lg[i]) - m);
                    nll.push_back(float(double(lg[tok[size_t(p + 1)]]) - m - std::log(z)));
                }
            }
            const float * lg = llama_get_logits_ith(ctx.get(), -1);
            for (int i = 0; i < n_vocab; ++i) if (!std::isfinite(lg[i])) { llama_batch_free(b); throw std::runtime_error("non-finite logits " + j.id); }
            std::vector<float> prompt_logits(lg, lg + n_vocab);
            std::vector<llama_token> sampled; std::string gen_text; const char * stop = "none"; int64_t T = n;
            if (j.gen > 0) {
                std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> smp(llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
                llama_sampler_chain_add(smp.get(), llama_sampler_init_top_k(20));
                llama_sampler_chain_add(smp.get(), llama_sampler_init_top_p(0.95f, 1));
                llama_sampler_chain_add(smp.get(), llama_sampler_init_min_p(0.0f, 1));
                llama_sampler_chain_add(smp.get(), llama_sampler_init_temp(1.0f));
                llama_sampler_chain_add(smp.get(), llama_sampler_init_dist(uint32_t(j.seed)));
                if (llama_sampler_get_seed(smp.get()) != uint32_t(j.seed)) { llama_batch_free(b); throw std::runtime_error("seed " + j.id); }
                stop = "cap";
                for (int i = 0; i < j.gen; ++i) {
                    const float * gl = llama_get_logits_ith(ctx.get(), -1);
                    for (int k = 0; k < n_vocab; ++k) if (!std::isfinite(gl[k])) { llama_batch_free(b); throw std::runtime_error("non-finite logits " + j.id); }
                    const llama_token id = llama_sampler_sample(smp.get(), ctx.get(), -1);   // samples AND accepts
                    if (id < 0 || id >= n_vocab) { llama_batch_free(b); throw std::runtime_error("sample outside vocab " + j.id); }
                    sampled.push_back(id);
                    if (llama_vocab_is_eog(vocab, id)) { stop = "eog"; break; }
                    gen_text += token_piece(vocab, id);
                    b.n_tokens = 1; b.token[0] = id; b.pos[0] = int32_t(T); b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1;
                    hk.pos = T;
                    const int rc = llama_decode(ctx.get(), b); llama_synchronize(ctx.get());
                    if (rc != 0) { llama_batch_free(b); throw std::runtime_error("gen decode rc " + std::to_string(rc) + " " + j.id); }
                    if (hk.failed) { llama_batch_free(b); throw std::runtime_error("hook failed " + j.id + ": " + hk.error); }
                    ++T;
                }
            }
            llama_batch_free(b);
            if (j.hook && hk.seen != uint64_t(NL) * uint64_t(T)) throw std::runtime_error("hook did not see every l_out " + j.id);
            if (j.hook && hk.seen_sub != 2 * uint64_t(NL) * uint64_t(T)) throw std::runtime_error("hook did not see every residual write " + j.id);
            if (hk.abl_writes != 2 * uint64_t(hk.abl_layers.size()) * uint64_t(T)) throw std::runtime_error("ablation write count " + j.id);
            if (hk.writes != hk.spec.size()) throw std::runtime_error("not every spec entry written " + j.id);
            if (j.record) for (float v : records[j.id]) if (!std::isfinite(v)) throw std::runtime_error("incomplete record " + j.id);
            const fs::path d = out / j.id; fs::create_directory(d);
            save_bytes(d / "logits.f32", prompt_logits.data(), size_t(n_vocab) * 4);
            if (j.gen > 0) { save_bytes(d / "sampled.i32", sampled.data(), sampled.size() * 4); save_bytes(d / "generated.txt", gen_text.data(), gen_text.size()); }
            save_bytes(d / "tokens.i32", tok.data(), tok.size() * 4);
            if (j.save) save_bytes(d / "l_out.f32", records[j.id].data(), records[j.id].size() * 4);
            if (j.nll) save_bytes(d / "nll.f32", nll.data(), nll.size() * 4);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            summary << "{\"id\":" << quote(j.id) << ",\"prompt\":" << quote(j.prompt.string()) << ",\"hook\":" << j.hook
                    << ",\"record\":" << j.record << ",\"save\":" << j.save << ",\"donor\":" << quote(j.donor) << ",\"spec\":" << quote(j.spec)
                    << ",\"n_tokens\":" << n << ",\"n_embd\":" << n_embd << ",\"n_vocab\":" << n_vocab << ",\"hooks_seen\":" << hk.seen
                    << ",\"writes\":" << hk.writes << ",\"ablate\":" << quote(j.ablate) << ",\"abl_writes\":" << hk.abl_writes
                    << ",\"residual_writes_seen\":" << hk.seen_sub << ",\"nll\":" << j.nll << ",\"gen\":" << j.gen << ",\"seed\":" << j.seed << ",\"sampled\":" << sampled.size()
                    << ",\"decoded_total\":" << T << ",\"stop\":" << quote(stop) << ",\"seconds\":" << s << "}\n" << std::flush;
            std::cout << j.id << ' ' << s << "s writes=" << hk.writes << std::endl;
            ctx.reset();
            // free donors no later job needs
            for (auto it = records.begin(); it != records.end();) {
                bool needed = false;
                for (const Job & k : jobs) if (&k > &j && k.donor == it->first) needed = true;
                it = needed ? std::next(it) : records.erase(it);
            }
        }
        model.reset(); llama_backend_free();
        std::ofstream(out / "DONE") << "ok\n";
        return 0;
    } catch (const std::exception & e) { std::cerr << "error: " << e.what() << '\n'; return 1; }
}
