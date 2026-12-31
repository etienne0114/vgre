// Decodes a PTX kernel and the functions it calls — see ptx_program.h.

#include "ptx_program.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <set>
#include <sstream>

namespace vgre {
namespace debug {

namespace {

constexpr size_t kOpenStack = 64 * 1024;   // per thread, when recursion or a call through a pointer leaves it open

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}
bool identChar(char c) { return std::isalnum((unsigned char)c) || c == '_' || c == '$' || c == '%' || c == '.'; }

std::vector<std::string> splitDots(const std::string& op) {
    std::vector<std::string> out;
    std::stringstream ss(op);
    for (std::string part; std::getline(ss, part, '.');) out.push_back(part);
    return out;
}
// Commas outside brackets separate operands.
std::vector<std::string> splitArgs(const std::string& s) {
    std::vector<std::string> out;
    int depth = 0;
    std::string cur;
    for (char c : s) {
        if (c == '[' || c == '{' || c == '(') ++depth;
        if (c == ']' || c == '}' || c == ')') --depth;
        if (c == ',' && depth == 0) { out.push_back(trim(cur)); cur.clear(); }
        else cur += c;
    }
    cur = trim(cur);
    if (!cur.empty()) out.push_back(cur);
    return out;
}

const std::map<std::string, Op>& opcodes() {
    static const auto* m = new std::map<std::string, Op>{
        {"ret", Op::Ret}, {"exit", Op::Exit}, {"trap", Op::Trap}, {"brkpt", Op::Nop}, {"bra", Op::Bra}, {"call", Op::Call},
        {"shfl", Op::Shfl}, {"vote", Op::Vote}, {"redux", Op::Redux}, {"match", Op::Match}, {"activemask", Op::ActiveMask},
        {"membar", Op::Fence}, {"fence", Op::Fence}, {"mov", Op::Mov}, {"isspacep", Op::Isspacep},
        {"ld", Op::Ld}, {"ldu", Op::Ld}, {"st", Op::St}, {"atom", Op::Atom}, {"red", Op::Atom}, {"multimem", Op::Multimem}, {"alloca", Op::Alloca},
        {"stacksave", Op::StackSave}, {"stackrestore", Op::StackRestore},
        {"add", Op::Add}, {"addc", Op::Add}, {"sub", Op::Sub}, {"subc", Op::Sub}, {"mul", Op::Mul}, {"mad", Op::Mad},
        {"madc", Op::Mad}, {"fma", Op::Mad}, {"mul24", Op::Mul24}, {"mad24", Op::Mad24}, {"div", Op::Div}, {"rem", Op::Rem},
        {"min", Op::Min}, {"max", Op::Max}, {"sad", Op::Sad}, {"neg", Op::Neg}, {"abs", Op::Abs}, {"popc", Op::Popc},
        {"clz", Op::Clz}, {"brev", Op::Brev}, {"bfind", Op::Bfind}, {"fns", Op::Fns}, {"bfe", Op::Bfe}, {"bfi", Op::Bfi},
        {"bmsk", Op::Bmsk}, {"szext", Op::Szext}, {"dp4a", Op::Dp4a}, {"dp2a", Op::Dp2a}, {"prmt", Op::Prmt},
        {"vadd", Op::Video}, {"vsub", Op::Video}, {"vabsdiff", Op::Video}, {"vmin", Op::Video}, {"vmax", Op::Video}, {"vshl", Op::Video},
        {"vshr", Op::Video}, {"vmad", Op::Video}, {"vset", Op::Video}, {"vadd2", Op::Video}, {"vsub2", Op::Video}, {"vavrg2", Op::Video},
        {"vabsdiff2", Op::Video}, {"vmin2", Op::Video}, {"vmax2", Op::Video}, {"vset2", Op::Video}, {"vadd4", Op::Video}, {"vsub4", Op::Video},
        {"vavrg4", Op::Video}, {"vabsdiff4", Op::Video}, {"vmin4", Op::Video}, {"vmax4", Op::Video}, {"vset4", Op::Video},
        {"and", Op::And}, {"or", Op::Or}, {"xor", Op::Xor}, {"not", Op::Not}, {"cnot", Op::Cnot}, {"lop3", Op::Lop3},
        {"shl", Op::Shl}, {"shr", Op::Shr}, {"shf", Op::Shf}, {"set", Op::Set}, {"setp", Op::Setp}, {"selp", Op::Selp},
        {"slct", Op::Slct}, {"cvt", Op::Cvt}, {"copysign", Op::Copysign}, {"testp", Op::Testp},
        {"sqrt", Op::Sqrt}, {"rsqrt", Op::Rsqrt}, {"rcp", Op::Rcp}, {"ex2", Op::Ex2}, {"lg2", Op::Lg2}, {"sin", Op::Sin},
        {"cos", Op::Cos}, {"tanh", Op::Tanh}, {"atan", Op::Atan}, {"asin", Op::Asin}, {"acos", Op::Acos}, {"cbrt", Op::Cbrt},
        {"erf", Op::Erf}, {"atan2", Op::Atan2}, {"tex", Op::Tex}, {"tld4", Op::Tld4}, {"txq", Op::Txq}, {"suq", Op::Suq},
        {"suld", Op::Suld}, {"sust", Op::Sust}, {"getctarank", Op::Getctarank}, {"nanosleep", Op::Nanosleep},
        {"pmevent", Op::Nop}, {"prefetch", Op::Nop}, {"prefetchu", Op::Nop}, {"breakpoint", Op::Nop}, {"setmaxnreg", Op::Nop},
        {"discard", Op::Nop}, {"applypriority", Op::Nop}, {"vgreprintf", Op::VgrePrintf},
    };
    return *m;
}

struct Decoder {
    PtxModule& mod;
    PtxProgram& prog;
    PtxKernel& kernel;
    std::string& err;
    std::vector<const PtxModule::Function*> sources;                 // of prog.functions
    std::map<std::string, int> index;
    std::map<std::string, int> sharedOff;                            // module-scope and per function ("fn\n" + name)
    std::vector<std::pair<std::string, size_t>> dynamicShared;       // …and its alignment
    std::vector<std::vector<int>> callees;                           // call graph
    bool openStack = false;

    bool fail(const std::string& why) { if (err.empty()) err = "PTX: " + why; return false; }

    // A statement of a body: `;`-terminated text, a label, or a scope brace.
    struct Statement { enum Kind { Text, Label, Open, Close } kind; std::string text; int line; };

    static bool statements(const PtxModule::Function& f, std::vector<Statement>& out, std::string& err) {
        const std::string& s = f.body;
        int line = f.bodyLine;
        for (size_t p = 0; p < s.size();) {
            if (std::isspace((unsigned char)s[p])) { line += s[p] == '\n'; ++p; continue; }
            if (s[p] == '{' || s[p] == '}') { out.push_back({s[p] == '{' ? Statement::Open : Statement::Close, "", line}); ++p; continue; }
            if (s[p] == ';') { ++p; continue; }
            if (s.compare(p, 5, ".loc ") == 0 || s.compare(p, 5, ".loc\t") == 0 || s.compare(p, 5, ".file") == 0) {
                while (p < s.size() && s[p] != '\n') ++p;
                continue;
            }
            size_t q = p;
            if (s[p] != '.' && s[p] != '@') {
                while (q < s.size() && identChar(s[q])) ++q;
                size_t c = q;
                while (c < s.size() && (s[c] == ' ' || s[c] == '\t')) ++c;
                if (q > p && c < s.size() && s[c] == ':' && (c + 1 >= s.size() || s[c + 1] != ':')) {
                    out.push_back({Statement::Label, s.substr(p, q - p), line});
                    p = c + 1;
                    continue;
                }
            }
            const int at = line;
            for (q = p; q < s.size() && s[q] != ';'; ++q) {
                line += s[q] == '\n';
                if (s[q] == '"') for (++q; q < s.size() && s[q] != '"'; ++q) if (s[q] == '\\') ++q;
            }
            if (q >= s.size()) { err = "PTX: unfinished statement '" + trim(s.substr(p, 60)) + "'"; return false; }
            out.push_back({Statement::Text, trim(s.substr(p, q - p)), at});
            p = q + 1;
        }
        return true;
    }

    int functionIndex(const PtxModule::Function* f) {
        const auto it = index.find(f->name);
        if (it != index.end()) return it->second;
        const int i = (int)prog.functions.size();
        index[f->name] = i;
        prog.functions.emplace_back();
        prog.functions.back().name = f->name;
        prog.byAddress[(uint64_t)(uintptr_t)f] = i;
        sources.push_back(f);
        return i;
    }

    // The functions a variable's initial value points to can be called through it.
    void reachThrough(const PtxModule::Variable& v, std::set<std::string>& seen) {
        if (!seen.insert(v.name).second) return;
        for (const auto& r : v.relocations) {
            if (const PtxModule::Variable* o = mod.variable(r.symbol)) reachThrough(*o, seen);
            else if (const PtxModule::Function* f = mod.function(r.symbol)) if (f->defined) functionIndex(f);
        }
    }

    int placeShared(size_t size, size_t align) {
        align = std::max<size_t>(align, 16);
        prog.sharedBytes = (int)((prog.sharedBytes + align - 1) / align * align);
        const int at = prog.sharedBytes;
        prog.sharedBytes += (int)size;
        return at;
    }

    // Everything the kernel can reach, and where its shared memory lies.
    bool collect(std::vector<std::vector<Statement>>& bodies) {
        std::set<std::string> seenVars;
        for (size_t i = 0; i < sources.size(); ++i) {
            const PtxModule::Function& f = *sources[i];
            bodies.emplace_back();
            if (!statements(f, bodies.back(), err)) return false;
            for (const Statement& st : bodies.back()) {
                if (st.kind != Statement::Text) continue;
                const std::string& t = st.text;
                const bool ext = t.compare(0, 7, ".extern") == 0;
                const size_t sh = ext ? t.find(".shared") : (t.compare(0, 7, ".shared") == 0 ? 0 : std::string::npos);
                if (sh != std::string::npos) {
                    PtxModule::Declaration d;
                    if (!PtxModule::parseDeclaration(t.substr(sh + 7), d)) return fail("bad declaration '" + t + "'");
                    if (d.unsized || ext) dynamicShared.push_back({f.name + "\n" + d.name, d.align});
                    else sharedOff[f.name + "\n" + d.name] = placeShared(d.bytes(), d.align);
                    continue;
                }
                if (t[0] == '.') continue;
                for (size_t p = 0; p < t.size();) {               // names in an instruction
                    if (!identChar(t[p])) { ++p; continue; }
                    size_t q = p;
                    while (q < t.size() && identChar(t[q])) ++q;
                    const std::string name = t.substr(p, q - p);
                    p = q;
                    if (name[0] == '%' && name.size() < 2) continue;
                    if (const auto* g = mod.function(name)) { if (g->defined && !g->entry) functionIndex(g); }
                    else if (const auto* v = mod.variable(name)) reachThrough(*v, seenVars);
                    else if (const auto* s = mod.shared(name)) {
                        if (sharedOff.count(name)) continue;
                        if (s->size == 0) {
                            bool have = false;
                            for (const auto& d : dynamicShared) have |= d.first == name;
                            if (!have) dynamicShared.push_back({name, s->align});
                        } else sharedOff[name] = placeShared(s->size, s->align);
                    }
                }
            }
        }
        if (!dynamicShared.empty()) {
            size_t align = 16;
            for (const auto& d : dynamicShared) align = std::max(align, d.second);
            prog.sharedBytes = placeShared(0, align);
            for (const auto& d : dynamicShared) sharedOff[d.first] = prog.sharedBytes;   // they alias each other
        }
        return true;
    }

    // ── One function ────────────────────────────────────────────────────────────
    PtxFunctionCode* fn = nullptr;
    int fnIndex = 0;
    std::map<std::string, PtxFormal> params{};                         // `.param` names in scope
    std::map<std::string, int> locals{};
    std::map<std::string, int> labels{};
    std::map<std::string, std::vector<std::string>> tableNames{};      // .branchtargets
    std::vector<std::pair<size_t, std::string>> fixups{};              // branches to resolve
    std::vector<std::pair<size_t, std::string>> tableFixups{};

    // `type` is the declaration's; a name without one tells by its prefix.
    int slotOf(const std::string& name, const std::string& type = "") {
        const auto it = fn->regs.find(name);
        if (it != fn->regs.end()) return it->second;
        const int s = (int)fn->regNames.size();
        fn->regs[name] = s;
        fn->regNames.push_back(name);
        fn->regPred.push_back(type.empty() ? name.compare(0, 2, "%p") == 0 : type == "pred");
        fn->regWide.push_back(type.empty() ? name.compare(0, 3, "%rd") == 0 || name.compare(0, 3, "%fd") == 0 : ptxTypeSize(type) >= 8);
        return s;
    }

    // A `{ … }` within a function (an inline asm statement, a call): what it declares hides
    // outer names of the same spelling and ends with it.
    struct Block {
        std::vector<std::pair<std::string, int>> hidden;             // name → the outer slot, -1: none
        std::vector<int> slots;                                      // free again after the block
        std::map<std::string, PtxFormal> params;
        std::map<std::string, int> locals, labels;
        size_t fixups;
    };
    std::vector<Block> blocks{};
    std::vector<int> freeSlots{};

    void declareRegister(const std::string& name, const std::string& type) {
        if (blocks.empty()) { slotOf(name, type); return; }
        const auto outer = fn->regs.find(name);
        blocks.back().hidden.push_back({name, outer == fn->regs.end() ? -1 : outer->second});
        fn->regs.erase(name);
        const bool pred = type == "pred", wide = ptxTypeSize(type) >= 8;
        for (size_t i = 0; i < freeSlots.size(); ++i) {
            const int s = freeSlots[i];
            if (fn->regPred[(size_t)s] != pred || fn->regWide[(size_t)s] != wide) continue;
            freeSlots.erase(freeSlots.begin() + (std::ptrdiff_t)i);
            fn->regs[name] = s;
            break;
        }
        blocks.back().slots.push_back(slotOf(name, type));
    }

    void closeBlock() {
        Block& b = blocks.back();
        for (auto h = b.hidden.rbegin(); h != b.hidden.rend(); ++h) {
            if (h->second < 0) fn->regs.erase(h->first);
            else fn->regs[h->first] = h->second;
        }
        freeSlots.insert(freeSlots.end(), b.slots.begin(), b.slots.end());
        for (size_t i = b.fixups; i < fixups.size();) {               // branches to the block's own labels
            const auto l = labels.find(fixups[i].second), o = b.labels.find(fixups[i].second);
            if (l == labels.end() || (o != b.labels.end() && o->second == l->second)) { ++i; continue; }
            prog.code[fixups[i].first].target = l->second;
            fixups.erase(fixups.begin() + (std::ptrdiff_t)i);
        }
        params = std::move(b.params);
        locals = std::move(b.locals);
        for (const auto& l : labels) if (!b.labels.count(l.first)) b.labels.insert(l);   // also reachable from outside
        labels = std::move(b.labels);
        blocks.pop_back();
    }

    bool formals(const std::string& text, bool returns, std::vector<PtxFormal>& out) {
        for (const std::string& one : splitArgs(text)) {
            const bool reg = one.find(".reg") != std::string::npos;
            PtxModule::Declaration d;
            if (!PtxModule::parseDeclaration(one, d)) return fail("bad parameter '" + one + "'");
            PtxFormal f;
            f.name = d.name;
            f.param = !reg;
            f.size = (int)d.bytes();
            if (reg) f.slot = slotOf(d.name, d.type);
            else {
                if (f.size <= 0) return fail("bad parameter '" + one + "'");
                const int a = (int)std::max<size_t>(d.align, 1);
                int& used = fnIndex == 0 && !returns ? prog.entryParamBytes : fn->paramBytes;
                f.off = used = (used + a - 1) / a * a;
                used += f.size;
                params[f.name] = f;
            }
            out.push_back(f);
        }
        return true;
    }

    static bool special(const std::string& s, Operand& o) {
        static const auto* m = new std::map<std::string, int>{
            {"%tid", kTid}, {"%ntid", kNtid}, {"%ctaid", kCtaid}, {"%nctaid", kNctaid}, {"%laneid", kLaneid}, {"%warpid", kWarpid},
            {"%nwarpid", kNwarpid}, {"%smid", kSmid}, {"%nsmid", kNsmid}, {"%gridid", kGridid}, {"%lanemask_eq", kLanemaskEq},
            {"%lanemask_le", kLanemaskLe}, {"%lanemask_lt", kLanemaskLt}, {"%lanemask_ge", kLanemaskGe}, {"%lanemask_gt", kLanemaskGt},
            {"%clock", kClock}, {"%clock64", kClock}, {"%clock_hi", kClockHi}, {"%globaltimer", kTimer}, {"%globaltimer_lo", kTimer},
            {"%globaltimer_hi", kTimerHi},
            // every block is a cluster of its own
            {"%clusterid", kCtaid}, {"%nclusterid", kNctaid}, {"%cluster_ctaid", kZero}, {"%cluster_nctaid", kOne},
            {"%cluster_ctarank", kZero}, {"%cluster_nctarank", kOne}, {"%is_explicit_cluster", kZero},
            {"%reserved_shared_memory_size", kZero}};
        const size_t dot = s.find('.');
        const auto it = m->find(s.substr(0, dot));
        if (it == m->end()) return false;
        o.kind = Operand::Special;
        o.slot = it->second;
        o.axis = dot == std::string::npos ? 0 : (uint8_t)(s[dot + 1] == 'y' ? 1 : s[dot + 1] == 'z' ? 2 : s[dot + 1] == 'w' ? 3 : 0);
        if (o.axis == 3) o.kind = Operand::Imm;                       // the fourth component is 0
        return true;
    }

    static bool number(const std::string& s, Ty ty, uint64_t& out) {
        if (s.empty()) return false;
        size_t p = 0;
        bool neg = false;
        while (p < s.size() && (s[p] == '-' || s[p] == '+' || s[p] == ' ')) { neg ^= s[p] == '-'; ++p; }
        if (p >= s.size() || (!std::isdigit((unsigned char)s[p]) && s[p] != '.')) return false;
        const std::string t = s.substr(p);
        const bool hexF = t.size() > 2 && t[0] == '0' && (t[1] == 'f' || t[1] == 'F'), hexD = t.size() > 2 && t[0] == '0' && (t[1] == 'd' || t[1] == 'D');
        const bool decimal = !hexF && !hexD && t.find('.') != std::string::npos;
        if (hexF || hexD || decimal) {
            double x;
            if (decimal) x = std::strtod(t.c_str(), nullptr);
            else {
                const uint64_t bits = std::strtoull(t.c_str() + 2, nullptr, 16);
                if (hexF) { float f; const uint32_t u = (uint32_t)bits; std::memcpy(&f, &u, 4); x = f; if (!neg && tyBytes(ty) != 8) { out = u; return true; } }
                else { std::memcpy(&x, &bits, 8); if (!neg && tyBytes(ty) != 4) { out = bits; return true; } }
            }
            if (neg) x = -x;
            if (tyBytes(ty) == 8) std::memcpy(&out, &x, 8);
            else { const float f = (float)x; uint32_t u; std::memcpy(&u, &f, 4); out = u; }
            return true;
        }
        char* end = nullptr;
        out = t.size() > 2 && t[0] == '0' && (t[1] == 'b' || t[1] == 'B') ? std::strtoull(t.c_str() + 2, &end, 2) : std::strtoull(t.c_str(), &end, 0);
        while (*end == 'U' || *end == 'u' || *end == 'L') ++end;
        if (*end && *end != ' ') return false;
        if (neg) out = (uint64_t)0 - out;
        return true;
    }

    // A register, number, special register, or the address a name stands for (`name + N`).
    bool operand(std::string s, Ty ty, Operand& o) {
        s = trim(s);
        o = Operand{};
        if (s.empty()) return fail("missing operand");
        if (s[0] == '!') { if (!operand(s.substr(1), ty, o)) return false; if (o.kind != Operand::Reg) return fail("bad operand '" + s + "'"); o.kind = Operand::NotReg; return true; }
        if (s[0] == '%') {
            const auto it = fn->regs.find(s);
            if (it != fn->regs.end()) { o.kind = Operand::Reg; o.slot = it->second; return true; }
            if (special(s, o)) return true;
            if (s.compare(0, 7, "%envreg") == 0) { o.kind = Operand::Imm; return true; }
            const size_t plus = s.find_first_of("+ ");
            if (plus == std::string::npos) { o.kind = Operand::Reg; o.slot = slotOf(s); return true; }
        }
        if (s == "_") return true;                                    // "not wanted"
        if (s == "WARP_SZ") { o.kind = Operand::Imm; o.imm = 32; return true; }
        if (number(s, ty, o.imm)) { o.kind = Operand::Imm; return true; }
        if (s.compare(0, 7, "generic") == 0 && s.find('(') != std::string::npos) {
            const size_t a = s.find('('), b = s.find(')');
            s = s.substr(a + 1, b - a - 1) + s.substr(b + 1);
        }
        size_t q = 0;
        while (q < s.size() && identChar(s[q])) ++q;
        const std::string name = s.substr(0, q), rest = trim(s.substr(q));
        uint64_t add = 0;
        if (!rest.empty() && !number(rest, Ty::B64, add)) return fail("bad operand '" + s + "'");
        if (named(name, o)) { o.imm += add; return true; }
        const auto r = fn->regs.find(name);                           // a register without a `%`
        if (r != fn->regs.end() && rest.empty()) { o.kind = Operand::Reg; o.slot = r->second; return true; }
        return fail("unknown operand '" + s + "'");
    }

    bool named(const std::string& name, Operand& o) {
        const auto p = params.find(name);
        if (p != params.end()) {
            o.kind = fnIndex == 0 && isEntryParam(name) ? Operand::EntryParam : Operand::FrameParam;
            o.imm = (uint64_t)p->second.off;
            return true;
        }
        const auto l = locals.find(name);
        if (l != locals.end()) { o.kind = Operand::Local; o.imm = (uint64_t)l->second; return true; }
        for (const std::string& key : {fn->name + "\n" + name, name}) {
            const auto s = sharedOff.find(key);
            if (s != sharedOff.end()) { o.kind = Operand::Imm; o.imm = (uint64_t)s->second; return true; }
        }
        if (PtxModule::Variable* v = mod.variable(name)) {
            if (v->external) return fail("'" + name + "' is declared .extern and defined by no module");
            o.kind = Operand::Variable;
            o.var = v;
            return true;
        }
        if (const PtxModule::Function* f = mod.function(name)) { o.kind = Operand::Imm; o.imm = (uint64_t)(uintptr_t)f; return true; }
        return false;
    }
    bool isEntryParam(const std::string& name) const {
        for (const PtxFormal& f : fn->params) if (f.name == name) return true;
        return false;
    }

    // `{a, b, c}` or one operand.
    bool operands(const std::string& s, Ty ty, std::vector<Operand>& out) {
        const bool group = !s.empty() && s[0] == '{';
        for (const std::string& one : group ? splitArgs(s.substr(1, s.rfind('}') - 1)) : std::vector<std::string>{s}) {
            Operand o;
            if (!operand(one, ty, o)) return false;
            out.push_back(o);
        }
        return true;
    }

    // `[base + off]`
    bool memory(const std::string& s, PtxOp& op) {
        if (s.size() < 2 || s[0] != '[') return fail("bad address '" + s + "'");
        std::string in = trim(s.substr(1, s.rfind(']') - 1));
        op.hasMem = true;
        const size_t plus = in.find_first_of("+-", 1);
        if (in[0] == '%' && plus != std::string::npos) {
            uint64_t off = 0;
            if (!number(trim(in.substr(plus)), Ty::B64, off)) return fail("bad address '" + s + "'");
            op.off = (int64_t)off;
            in = trim(in.substr(0, plus));
        }
        return operand(in, Ty::B64, op.base);
    }

    static bool has(const std::vector<std::string>& parts, const char* w) {
        return std::find(parts.begin() + 1, parts.end(), w) != parts.end();
    }

    bool call(const std::string& text, PtxOp& op) {
        // call[.uni] [(ret, …),] target [, (arg, …)] [, prototype];
        std::vector<std::string> a = splitArgs(trim(text.substr(text.find_first_of(" \t") == std::string::npos ? text.size() : text.find_first_of(" \t"))));
        PtxCallSite c;
        size_t i = 0;
        auto list = [&](const std::string& s, std::vector<PtxFormal>& out, bool values) {
            for (const std::string& one : splitArgs(s.substr(1, s.rfind(')') - 1))) {
                const auto p = params.find(one);
                PtxFormal f;
                Operand o;
                if (p != params.end()) f = p->second;
                else {
                    if (!operand(one, Ty::B64, o)) return false;
                    if (!values && o.kind != Operand::Reg) return fail("a call returns into '" + one + "'");
                    f.param = false;
                    f.slot = o.slot;
                }
                out.push_back(f);
                if (values) c.argValues.push_back(o);
            }
            return true;
        };
        if (i < a.size() && a[i][0] == '(') { if (!list(a[i], c.returns, false)) return false; ++i; }
        if (i >= a.size()) return fail("bad call '" + text + "'");
        const std::string target = a[i++];
        if (i < a.size() && a[i][0] == '(' && !list(a[i], c.args, true)) return false;
        if (target[0] == '%') {
            if (!operand(target, Ty::B64, c.through)) return false;
            openStack = true;
        } else if (const PtxModule::Function* f = mod.function(target)) {
            if (f->defined) {
                c.callee = functionIndex(f);
                callees[(size_t)fnIndex].push_back(c.callee);
            } else c.callee = builtin(target);
        } else c.callee = builtin(target);
        if (c.callee == PtxCallSite::Indirect && target[0] != '%') return fail("call to undefined function '" + target + "'");
        op.target = (int)prog.calls.size();
        prog.calls.push_back(std::move(c));
        return true;
    }
    static int builtin(const std::string& name) {
        return name == "vprintf" ? PtxCallSite::Vprintf : name == "malloc" ? PtxCallSite::Malloc : name == "free" ? PtxCallSite::Free
             : name == "__assertfail" ? PtxCallSite::AssertFail : name == "cudaGraphSetConditional" ? PtxCallSite::SetConditional : PtxCallSite::Indirect;
    }

    static bool comparison(const std::string& s, Cmp& c) {
        static const auto* m = new std::map<std::string, Cmp>{
            {"eq", Cmp::Eq}, {"ne", Cmp::Ne}, {"lt", Cmp::Lt}, {"le", Cmp::Le}, {"gt", Cmp::Gt}, {"ge", Cmp::Ge}, {"lo", Cmp::Lt}, {"ls", Cmp::Le},
            {"hi", Cmp::Gt}, {"hs", Cmp::Ge}, {"equ", Cmp::Equ}, {"neu", Cmp::Neu}, {"ltu", Cmp::Ltu}, {"leu", Cmp::Leu}, {"gtu", Cmp::Gtu},
            {"geu", Cmp::Geu}, {"num", Cmp::Num}, {"nan", Cmp::Nan}};
        const auto it = m->find(s);
        if (it == m->end()) return false;
        c = it->second;
        return true;
    }

    // Takes `.h10`, `.b3210`, `.b2` off the end of a register's name.
    static std::string selector(std::string& s) {
        const size_t dot = s.rfind('.');
        if (dot == std::string::npos || dot + 2 >= s.size() || (s[dot + 1] != 'h' && s[dot + 1] != 'b')) return "";
        for (size_t i = dot + 2; i < s.size(); ++i) if (s[i] < '0' || s[i] > '7') return "";
        const std::string sel = s.substr(dot + 1);
        s = trim(s.substr(0, dot));
        return sel;
    }

    // v<op>[2|4][.dtype].atype.btype[.sat][…] d[.mask], a[.sel], b[.sel][, c]
    bool video(const PtxInstr& ins, const std::vector<std::string>& parts, const std::vector<Ty>& types, PtxOp& op) {
        static const std::map<std::string, VideoOp> ops = {
            {"vadd", VideoOp::Add}, {"vsub", VideoOp::Sub}, {"vabsdiff", VideoOp::AbsDiff}, {"vavrg", VideoOp::Avrg}, {"vmin", VideoOp::Min},
            {"vmax", VideoOp::Max}, {"vshl", VideoOp::Shl}, {"vshr", VideoOp::Shr}, {"vmad", VideoOp::Mad}, {"vset", VideoOp::Set}};
        PtxVideo& v = op.video;
        std::string name = parts[0];
        if (name.back() == '2' || name.back() == '4') { v.lanes = (uint8_t)(name.back() - '0'); name.pop_back(); }
        v.op = ops.at(name);
        const auto bad = [&] { return fail("bad '" + ins.text + "'"); };
        const size_t first = v.op == VideoOp::Set ? 0 : 1;            // vset has no type for d: 0 or 1
        if (types.size() != first + 2 || ins.args.size() < 3) return bad();
        v.dSigned = first && tySigned(types[0]);
        v.aSigned = tySigned(types[first]);
        v.bSigned = tySigned(types[first + 1]);
        v.sat = has(parts, "sat");
        v.clamp = has(parts, "clamp");
        v.plusOne = has(parts, "po");
        v.shift = has(parts, "shr7") ? 7 : has(parts, "shr15") ? 15 : 0;
        v.second = has(parts, "add") ? PtxVideo::Sum : has(parts, "min") ? PtxVideo::Least : has(parts, "max") ? PtxVideo::Greatest : PtxVideo::None;
        if (v.op == VideoOp::Set) {
            bool known = false;
            for (size_t i = 1; i < parts.size(); ++i) known = comparison(parts[i], op.cmp) || known;
            if (!known) return bad();
        }
        const uint8_t width = (uint8_t)(32 / v.lanes);
        std::vector<std::string> a = ins.args;
        bool* const negated[] = {nullptr, &v.negA, &v.negB, &v.negC};
        for (size_t i = 1; i < a.size() && i < 4; ++i)
            if (v.op == VideoOp::Mad && a[i].size() > 1 && a[i][0] == '-' && a[i][1] == '%') { *negated[i] = true; a[i] = trim(a[i].substr(1)); }
        const std::string sel[3] = {selector(a[0]), selector(a[1]), selector(a[2])};
        if (v.lanes == 1) {
            const auto part = [&](const std::string& s, uint8_t& from, uint8_t& bits) {
                if (s.empty()) return true;
                const int at = s[1] - '0';
                bits = s[0] == 'h' ? 16 : 8;
                from = (uint8_t)(from + at * bits / 8);
                return s.size() == 2 && at < 32 / bits;
            };
            uint8_t to = 0;
            if (!part(sel[1], v.aFrom[0], v.aBits) || !part(sel[2], v.bFrom[0], v.bBits) || !part(sel[0], to, v.dBits)) return bad();
            if (!sel[0].empty()) v.mask = (uint8_t)(1 + to);
            if (!sel[0].empty() && a.size() < 4) return bad();        // the rest of d comes from c
        } else {
            v.aBits = v.bBits = v.dBits = width;
            const int bytes = width / 8;
            for (int i = 0; i < v.lanes; ++i) { v.aFrom[i] = (uint8_t)(i * bytes); v.bFrom[i] = (uint8_t)(4 + i * bytes); }
            v.mask = (uint8_t)((1 << v.lanes) - 1);
            for (int k = 0; k < 3; ++k) {
                if (sel[k].empty()) continue;
                if ((sel[k][0] == 'h') != (v.lanes == 2)) return bad();
                const int n = (int)sel[k].size() - 1;
                if (k == 0) {                                         // the lanes named
                    v.mask = 0;
                    for (int i = 0; i < n; ++i) { if (sel[k][(size_t)i + 1] - '0' >= v.lanes) return bad(); v.mask = (uint8_t)(v.mask | 1 << (sel[k][(size_t)i + 1] - '0')); }
                } else {                                              // written with the last lane first
                    if (n != v.lanes) return bad();
                    for (int i = 0; i < n; ++i) {
                        const int at = sel[k][(size_t)(n - i)] - '0';
                        if (at >= 2 * v.lanes) return bad();
                        (k == 1 ? v.aFrom : v.bFrom)[i] = (uint8_t)(at * bytes);
                    }
                }
            }
        }
        if ((v.second || v.op == VideoOp::Mad) && a.size() < 4) return bad();
        op.ty = Ty::B32;
        Operand o;
        if (!operand(a[0], Ty::B32, o)) return false;
        if (o.kind != Operand::Reg && o.kind != Operand::None) return bad();
        op.d.push_back(o);
        for (size_t i = 1; i < a.size(); ++i) { if (!operand(a[i], Ty::B32, o = Operand())) return false; op.s.push_back(o); }
        return true;
    }

    // b128, u4, f16x4, e4m3x2, …: a type by its form, whether or not it is one we know.
    static bool typeLike(const std::string& s) {
        size_t p = 0;
        const auto digits = [&] { const size_t from = p; while (p < s.size() && std::isdigit((unsigned char)s[p])) ++p; return p > from; };
        if (s.compare(0, 2, "bf") == 0) p = 2;
        else if (!s.empty() && std::strchr("busfe", s[0])) p = 1;
        else return false;
        if (!digits()) return false;
        if (s[0] == 'e' && (p >= s.size() || s[p++] != 'm' || !digits())) return false;
        return p == s.size() || (s[p++] == 'x' && digits() && p == s.size());
    }

    bool instruction(PtxInstr& ins, PtxOp& op) {
        const std::vector<std::string> parts = splitDots(ins.op);
        const std::string& m = parts[0];
        std::vector<Ty> types;
        for (size_t i = 1; i < parts.size(); ++i) {
            if (ptxType(parts[i]) != Ty::None) types.push_back(ptxType(parts[i]));
            else if (typeLike(parts[i])) return fail("unsupported type '." + parts[i] + "' (" + ins.text + ")");
        }
        if (!types.empty()) op.ty = types.back();
        const std::vector<std::string>& a = ins.args;
        auto need = [&](size_t n) { return a.size() >= n || fail("'" + ins.text + "' lacks operands"); };
        // The common shape: one destination, the rest read.
        auto plain = [&](size_t dst, Ty dt, Ty st) {
            for (size_t i = 0; i < a.size(); ++i) {
                if (i < dst) {
                    const size_t bar = a[i].find('|');                 // d|p
                    Operand o;
                    if (!operand(a[i].substr(0, bar), dt, o)) return false;
                    if (o.kind != Operand::Reg && o.kind != Operand::None) return fail("'" + ins.text + "' writes to '" + a[i] + "'");
                    op.d.push_back(o);
                    if (bar != std::string::npos) { if (!operand(a[i].substr(bar + 1), Ty::Pred, o)) return false; op.d.push_back(o); }
                } else if (!operands(a[i], st, op.s)) return false;
            }
            return true;
        };

        op.rnd = has(parts, "rn") || has(parts, "rni") ? Rnd::N : has(parts, "rz") || has(parts, "rzi") ? Rnd::Z
               : has(parts, "rm") || has(parts, "rmi") ? Rnd::M : has(parts, "rp") || has(parts, "rpi") ? Rnd::P : Rnd::None;
        static const struct { const char* w; uint32_t f; } kFlags[] = {
            {"ftz", kFtz}, {"sat", kSat}, {"hi", kHi}, {"wide", kWide}, {"cc", kCcOut}, {"l", kLeft}, {"wrap", kWrap}, {"nan", kNanMode},
            {"abs", kAbsMode}, {"shiftamt", kShiftAmt}, {"to", kTo}, {"rni", kInt}, {"rzi", kInt}, {"rmi", kInt}, {"rpi", kInt}, {"any", kAny}, {"all", kAll},
            {"uni", kUni}, {"popc", kPopc}, {"cta", kBlock}, {"acquire", kAcquire}, {"release", kRelease}, {"acq_rel", kAcquire | kRelease},
            {"seq_cst", kAcquire | kRelease}, {"unified", kUnified}, {"cube", kCube}, {"acube", kCube | kArray}, {"a1d", kArray}, {"a2d", kArray},
            {"level", kLevel}, {"grad", kGrad}, {"trap", kTrapMode}, {"zero", kZeroMode}, {"relu", kRelu}, {"approx", kApprox}, {"full", kApprox}};
        for (const auto& f : kFlags) if (has(parts, f.w)) op.flags |= f.f;
        op.space = has(parts, "global") ? Space::Global : has(parts, "shared") ? Space::Shared : has(parts, "local") ? Space::Local
                 : has(parts, "param") ? Space::Param : has(parts, "const") ? Space::Const : Space::Generic;

        if (m == "bar" || m == "barrier") {
            if (has(parts, "warp")) { op.op = Op::BarWarp; return a.empty() || plain(0, Ty::None, Ty::B32); }
            if (has(parts, "red")) {
                op.op = Op::BarRed;
                op.boolOp = has(parts, "and") ? Bool::And : has(parts, "or") ? Bool::Or : Bool::None;
                return need(3) && plain(1, op.ty, Ty::Pred);
            }
            op.op = has(parts, "arrive") ? Op::Nop : Op::BarSync;
            return true;
        }
        if (m == "brx") {
            op.op = Op::BrxIdx;
            if (!need(2)) return false;
            tableFixups.push_back({prog.code.size(), a[1]});
            op.s.emplace_back();
            return operand(a[0], Ty::U32, op.s[0]);
        }
        if (m == "cvta") {
            op.op = op.space == Space::Shared ? Op::CvtaShared : op.space == Space::Local ? Op::CvtaLocal : Op::Mov;
            return need(2) && plain(1, op.ty, op.ty);
        }
        if (m.compare(0, 7, "vgretex") == 0 || m.compare(0, 8, "vgresurf") == 0) {
            op.op = Op::VgreTex;
            return plain(m == "vgresurf2dwrite" ? 0 : 1, Ty::F32, Ty::B32);
        }
        const auto it = opcodes().find(m);
        if (it == opcodes().end()) return fail("unsupported instruction '" + ins.op + "' (" + ins.text + ")");
        op.op = it->second;
        if (m == "addc" || m == "subc" || m == "madc") op.flags |= kCcIn;

        switch (op.op) {
        case Op::Nop: case Op::Ret: case Op::Exit: case Op::Trap: return true;
        case Op::VgrePrintf:                                         // decoded where it runs: its operands carry text
            for (size_t i = 1; i < a.size(); ++i) {
                Operand o;
                if (a[i][0] == '%' && !operand(a[i], Ty::B64, o)) return false;
                if (a[i][0] != '%' && a[i][0] != 'x' && !operand(a[i], Ty::B64, o)) return false;
                op.s.push_back(o);
            }
            return need(1);
        case Op::Bra:
            if (!need(1)) return false;
            fixups.push_back({prog.code.size(), a.back()});
            return true;
        case Op::Call: return call(ins.text[0] == '@' ? trim(ins.text.substr(ins.text.find_first_of(" \t"))) : ins.text, op);
        case Op::Fence: case Op::Nanosleep: return op.op == Op::Fence || plain(0, Ty::None, Ty::U32);
        case Op::Shfl:
            op.mode = has(parts, "up") ? 1 : has(parts, "down") ? 2 : has(parts, "bfly") ? 3 : 0;
            return need(4) && plain(1, Ty::B32, Ty::B32);
        case Op::Vote:
            op.mode = has(parts, "ballot") ? 0 : has(parts, "all") ? 1 : has(parts, "uni") ? 3 : 2;
            return need(2) && plain(1, op.mode ? Ty::Pred : Ty::B32, Ty::Pred);
        case Op::Match: op.mode = has(parts, "all"); return need(3) && plain(1, Ty::B32, op.ty);
        case Op::Redux:
            op.rmw = has(parts, "min") ? Rmw::Min : has(parts, "max") ? Rmw::Max : has(parts, "and") ? Rmw::And : has(parts, "or") ? Rmw::Or
                   : has(parts, "xor") ? Rmw::Xor : Rmw::Add;
            return need(3) && plain(1, op.ty, op.ty);
        case Op::Ld: {
            if (!need(2) || !memory(a[1], op)) return false;
            return operands(a[0], op.ty, op.d);
        }
        case Op::St: return need(2) && memory(a[0], op) && operands(a[1], op.ty, op.s);
        case Op::Atom: {
            static const std::pair<const char*, Rmw> k[] = {{"add", Rmw::Add}, {"exch", Rmw::Exch}, {"cas", Rmw::Cas}, {"and", Rmw::And}, {"or", Rmw::Or},
                {"xor", Rmw::Xor}, {"min", Rmw::Min}, {"max", Rmw::Max}, {"inc", Rmw::Inc}, {"dec", Rmw::Dec}};
            bool found = false;
            for (const auto& e : k) if (has(parts, e.first)) { op.rmw = e.second; found = true; }
            const int size = tyBytes(op.ty);
            if (!found || (size != 4 && size != 8) || (tyFloat(op.ty) && op.rmw != Rmw::Add && op.rmw != Rmw::Exch && op.rmw != Rmw::Min && op.rmw != Rmw::Max))
                return fail("unsupported instruction '" + ins.op + "' (" + ins.text + ")");
            const size_t at = m == "atom" ? 1 : 0;
            if (!need(at + (op.rmw == Rmw::Cas ? 3 : 2)) || !memory(a[at], op)) return false;
            if (at) { op.d.emplace_back(); if (!operand(a[0], op.ty, op.d[0])) return false; }
            for (size_t i = at + 1; i < a.size(); ++i) { Operand o; if (!operand(a[i], op.ty, o)) return false; op.s.push_back(o); }
            return true;
        }
        case Op::Multimem: {
            // multimem.(ld_reduce|st|red)[.semantics][.scope][.op][.vec].type
            const bool load = has(parts, "ld_reduce"), store = has(parts, "st");
            static const std::pair<const char*, Rmw> k[] = {{"add", Rmw::Add}, {"min", Rmw::Min}, {"max", Rmw::Max},
                {"and", Rmw::And}, {"or", Rmw::Or}, {"xor", Rmw::Xor}};
            bool found = store;
            for (const auto& e : k) if (has(parts, e.first)) { op.rmw = e.second; found = !store; }
            const int size = tyBytes(op.ty);
            const bool bitwise = op.rmw == Rmw::And || op.rmw == Rmw::Or || op.rmw == Rmw::Xor;
            if (!found || !(load || store || has(parts, "red")) || (size != 4 && size != 8 && !(size == 2 && tyFloat(op.ty))) ||
                ((tyFloat(op.ty) || tyHalf(op.ty) != Ty::None) && bitwise))
                return fail("unsupported instruction '" + ins.op + "' (" + ins.text + ")");
            op.mode = load ? 0 : store ? 1 : 2;
            return need(2) && memory(a[load ? 1 : 0], op) && operands(a[load ? 0 : 1], op.ty, load ? op.d : op.s);
        }
        case Op::Set: case Op::Setp: {
            // set[p].cmp[.bool][.ftz].[dT.]sT d[|q], a, b [, [!]c]
            if (parts.size() < 3 || !comparison(parts[1], op.cmp)) return fail("bad comparison '" + ins.op + "'");
            op.boolOp = has(parts, "and") ? Bool::And : has(parts, "or") ? Bool::Or : has(parts, "xor") ? Bool::Xor : Bool::None;
            op.flags &= ~(uint32_t)(kHi | kNanMode);                  // .hi and .nan are comparisons here
            op.ty2 = op.ty;
            if (op.op == Op::Setp) op.ty = Ty::Pred;
            else if (types.size() > 1) op.ty = types[types.size() - 2];
            else if (!tyFloat(op.ty)) op.ty = Ty::B32;
            if (!need(op.boolOp == Bool::None ? 3 : 4)) return false;
            if (tyBytes(op.ty2) == 4 && op.ty2 > Ty::Pred && (op.op == Op::Set || tyHalf(op.ty2) == Ty::None))
                return fail("unsupported instruction '" + ins.op + "' (" + ins.text + ")");
            return plain(1, op.ty, op.ty2);
        }
        case Op::Slct:                                               // slct.dT.(s32|f32) d, a, b, c
            if (types.size() < 2 || !need(4)) return fail("bad '" + ins.text + "'");
            op.ty = types[0]; op.ty2 = types[1];
            return plain(1, op.ty, op.ty);
        case Op::Cvt:
            if (types.size() < 2 || !need(2)) return fail("bad '" + ins.text + "'");
            op.ty = types[types.size() - 2]; op.ty2 = types.back();
            if (tyHalf(op.ty) != Ty::None ? op.ty2 != Ty::F32 || a.size() != 3 : op.ty > Ty::Pred || op.ty2 > Ty::Pred)
                return fail("unsupported instruction '" + ins.op + "' (" + ins.text + ")");
            return plain(1, op.ty, op.ty2);
        case Op::Isspacep: return need(2) && plain(1, Ty::Pred, Ty::B64);
        case Op::Testp:
            op.mode = has(parts, "finite") ? 0 : has(parts, "infinite") ? 1 : has(parts, "number") ? 2 : has(parts, "notanumber") ? 3 : has(parts, "normal") ? 4 : 5;
            return need(2) && plain(1, Ty::Pred, op.ty);
        case Op::Lop3:
            op.boolOp = has(parts, "and") ? Bool::And : has(parts, "or") ? Bool::Or : has(parts, "xor") ? Bool::Xor : Bool::None;
            return need(5) && plain(1, op.ty, op.ty);
        case Op::Prmt: {
            static const char* const k[] = {"f4e", "b4e", "rc8", "ecl", "ecr", "rc16"};
            for (int i = 0; i < 6; ++i) if (has(parts, k[i])) op.mode = (uint8_t)(i + 1);
            return need(op.mode ? 3 : 4) && plain(1, Ty::B32, Ty::B32);
        }
        case Op::Dp4a: case Op::Dp2a:                                // dT.aT.bT
            if (types.size() < 3 || !need(4)) return fail("bad '" + ins.text + "'");
            op.ty = types[0]; op.ty2 = types[1]; op.mode = tySigned(types[2]);
            return plain(1, op.ty, Ty::B32);
        case Op::Video: return video(ins, parts, types, op);
        case Op::Bmsk: case Op::Szext: return need(3) && plain(1, op.ty, op.ty);
        case Op::Alloca: return need(2) && plain(1, op.ty, op.ty);
        case Op::StackSave: return need(1) && plain(1, op.ty, op.ty);
        case Op::StackRestore: return need(1) && plain(0, op.ty, op.ty);
        case Op::ActiveMask: case Op::Getctarank: return need(1) && plain(1, op.ty, op.ty);
        case Op::Tex: case Op::Tld4: case Op::Suld: case Op::Sust: return texture(ins, parts, types, op);
        case Op::Txq: case Op::Suq: {
            static const char* const k[] = {"width", "height", "depth", "channel_data_type", "channel_order", "normalized_coords", "array_size", "num_mipmap_levels"};
            op.mode = 255;
            for (int i = 0; i < 8; ++i) if (has(parts, k[i])) op.mode = (uint8_t)i;
            if (op.mode == 255) return fail("unsupported query '" + ins.op + "'");
            if (!need(2)) return false;
            op.d.emplace_back();
            return operand(a[0], Ty::B32, op.d[0]) && memory(a[1], op);
        }
        case Op::Shl: case Op::Shr: return need(3) && plain(1, op.ty, op.ty);
        case Op::Mov:
            if (need(2) && (a[0][0] == '{' || a[1][0] == '{')) {
                if (!operands(a[0], op.ty, op.d) || !operands(a[1], op.ty, op.s)) return false;
                const size_t n = op.d.size() * op.s.size();
                return (n == 2 || n == 4 || n == 8) && n <= (size_t)tyBytes(op.ty) ? true : fail("bad '" + ins.text + "'");
            }
            return need(2) && plain(1, op.ty, op.ty);
        case Op::Not: case Op::Cnot: case Op::Neg: case Op::Abs: case Op::Popc: case Op::Clz: case Op::Brev: case Op::Bfind:
        case Op::Sqrt: case Op::Rsqrt: case Op::Rcp: case Op::Ex2: case Op::Lg2: case Op::Sin: case Op::Cos: case Op::Tanh: case Op::Atan:
        case Op::Asin: case Op::Acos: case Op::Cbrt: case Op::Erf: return need(2) && plain(1, op.ty, op.ty);
        case Op::Mad: case Op::Mad24: case Op::Sad: case Op::Bfe: case Op::Shf: case Op::Selp: case Op::Fns: return need(4) && plain(1, op.ty, op.ty);
        case Op::Bfi: return need(5) && plain(1, op.ty, op.ty);
        default: return need(3) && plain(1, op.ty, op.ty);           // two-operand arithmetic
        }
    }

    // tex.geom.v4.dT.cT {d…}, [tex[, sampler], {c…}] [, lod | {dx…}, {dy…}]
    // suld.b.geom[.vN].dT.clamp {d…}, [surf, {c…}] · sust.b.geom[.vN].T.clamp [surf, {c…}], {v…}
    bool texture(const PtxInstr& ins, const std::vector<std::string>& parts, const std::vector<Ty>& types, PtxOp& op) {
        const std::vector<std::string>& a = ins.args;
        const bool store = op.op == Op::Sust;
        if (a.size() < 2) return fail("'" + ins.text + "' lacks operands");
        op.dims = has(parts, "3d") ? 3 : has(parts, "2d") || has(parts, "a2d") ? 2 : (op.flags & kCube) ? 3 : 1;
        if (op.op == Op::Tex) {
            if (types.size() < 2) return fail("bad '" + ins.text + "'");
            op.ty = types[types.size() - 2]; op.ty2 = types.back();
        } else op.ty2 = Ty::S32;
        if (op.op == Op::Tld4) {
            op.ty = types.empty() ? Ty::F32 : types[0]; op.ty2 = Ty::F32;
            op.mode = has(parts, "g") ? 1 : has(parts, "b") ? 2 : has(parts, "a") ? 3 : 0;
        }
        if ((op.op == Op::Suld || store) && has(parts, "p")) return fail("unsupported formatted surface access '" + ins.op + "'");
        const std::string& where = a[store ? 0 : 1];
        if (where.empty() || where[0] != '[') return fail("bad '" + ins.text + "'");
        const std::vector<std::string> w = splitArgs(where.substr(1, where.rfind(']') - 1));
        if (w.size() < 2) return fail("bad '" + ins.text + "'");
        if (!operand(w[0], Ty::B64, op.base)) return false;
        op.hasMem = true;
        const size_t coordAt = w.size() - 1;
        // The layer index is an integer, whatever the coordinates are.
        if (!operands(w[coordAt], op.ty2, op.s)) return false;
        op.coords = (uint8_t)op.s.size();
        const size_t want = (size_t)op.dims + ((op.flags & kArray) ? 1 : 0);
        if (op.s.size() < want) return fail("'" + ins.text + "' lacks coordinates");
        if (!operands(a[store ? 1 : 0], op.ty, store ? op.s : op.d)) return false;
        for (size_t i = 2; i < a.size(); ++i) if (!operands(a[i], Ty::F32, op.s)) return false;
        return true;
    }

    bool declaration(const std::string& t) {
        const size_t sp = t.find_first_of(" \t\n(");
        const std::string kind = t.substr(0, sp), rest = sp == std::string::npos ? std::string() : t.substr(sp);
        if (kind == ".reg") {
            // `.reg .b32 %r<7>, %x;`
            std::string type;
            for (const std::string& one : splitArgs(rest)) {
                PtxModule::Declaration d;
                if (!PtxModule::parseDeclaration(type.empty() ? one : "." + type + " " + one, d)) return fail("bad declaration '" + t + "'");
                type = d.type;
                if (d.range > 0) for (int i = 0; i < d.range; ++i) declareRegister(d.name + std::to_string(i), d.type);
                else declareRegister(d.name, d.type);
            }
            return true;
        }
        if (kind == ".param" || kind == ".local") {
            PtxModule::Declaration d;
            if (!PtxModule::parseDeclaration(rest, d) || d.bytes() == 0) return fail("bad declaration '" + t + "'");
            int& used = kind == ".param" ? fn->paramBytes : fn->localBytes;
            const int al = (int)std::max<size_t>(d.align, 1);
            used = (used + al - 1) / al * al;
            if (kind == ".param") {
                PtxFormal f;
                f.name = d.name; f.off = used; f.size = (int)d.bytes();
                params[d.name] = f;
            } else locals[d.name] = used;
            used += (int)d.bytes();
            return true;
        }
        return true;   // .shared was placed by collect(); .pragma, .callprototype, … say nothing about execution
    }

    bool function(int i, const std::vector<Statement>& body) {
        fnIndex = i;
        PtxFunctionCode built;
        built.name = prog.functions[(size_t)i].name;
        fn = &built;
        params.clear(); locals.clear(); labels.clear(); tableNames.clear(); fixups.clear(); tableFixups.clear();
        const PtxModule::Function& f = *sources[(size_t)i];
        fn->entry = (int)prog.code.size();
        if (!formals(f.returns, true, fn->returns) || !formals(f.params, false, fn->params)) return false;
        blocks.clear();
        freeSlots.clear();
        std::string pendingLabel;
        for (const Statement& st : body) {
            if (st.kind == Statement::Label) {
                labels[st.text] = (int)prog.code.size();
                pendingLabel = st.text;
                continue;
            }
            if (st.kind == Statement::Open) {
                blocks.push_back({{}, {}, params, locals, labels, fixups.size()});
                continue;
            }
            if (st.kind == Statement::Close) {
                if (blocks.empty()) return fail("unbalanced '}'");
                closeBlock();
                continue;
            }
            if (st.text[0] == '.') {
                if (st.text.compare(0, 14, ".branchtargets") == 0) {
                    std::string list = st.text.substr(14);
                    tableNames[pendingLabel] = splitArgs(list);
                } else if (!declaration(st.text)) return false;
                continue;
            }
            PtxInstr ins;
            ins.line = st.line;
            ins.text = st.text;
            std::string s = st.text;
            PtxOp op;
            if (s[0] == '@') {
                const size_t sp = s.find_first_of(" \t\n");
                if (sp == std::string::npos) return fail("bad guard '" + s + "'");
                ins.pred = s.substr(1, sp - 1);
                if (ins.pred[0] == '!') { ins.predNeg = true; ins.pred = ins.pred.substr(1); }
                op.pred = slotOf(ins.pred, "pred");
                op.predNeg = ins.predNeg;
                s = trim(s.substr(sp));
            }
            const size_t sp = s.find_first_of(" \t\n");
            ins.op = s.substr(0, sp);
            if (sp != std::string::npos) ins.args = splitArgs(trim(s.substr(sp)));
            if (!instruction(ins, op)) return false;
            // A signed value loaded or converted into a wider register is sign-extended to it.
            if ((op.op == Op::Ld || op.op == Op::Cvt) && tySigned(op.ty) && tyBytes(op.ty) < 8)
                for (const Operand& o : op.d) if (o.kind == Operand::Reg && fn->regWide[(size_t)o.slot]) op.flags |= kWide;
            kernel.code.push_back(std::move(ins));
            prog.code.push_back(std::move(op));
        }
        if (i == 0 && prog.code.empty()) return fail("empty kernel body");
        // Running off the end returns.
        if ((int)prog.code.size() == fn->entry || prog.code.back().op != Op::Ret || prog.code.back().pred >= 0 ||
            [&] { for (const auto& l : labels) if (l.second == (int)prog.code.size()) return true; return false; }()) {
            PtxInstr ins;
            ins.op = ins.text = "ret";
            kernel.code.push_back(ins);
            PtxOp op;
            op.op = Op::Ret;
            prog.code.push_back(op);
        }
        for (const auto& x : fixups) {
            const auto l = labels.find(x.second);
            if (l == labels.end()) return fail("unknown label '" + x.second + "'");
            prog.code[x.first].target = l->second;
        }
        for (const auto& x : tableFixups) {
            const auto n = tableNames.find(x.second);
            if (n == tableNames.end()) return fail("unknown branch table '" + x.second + "'");
            std::vector<int> pcs;
            for (const std::string& name : n->second) {
                const auto l = labels.find(name);
                if (l == labels.end()) return fail("unknown label '" + name + "'");
                pcs.push_back(l->second);
            }
            prog.code[x.first].target = (int)prog.tables.size();
            prog.tables.push_back(std::move(pcs));
        }
        for (const auto& l : labels) kernel.labels.insert(l);
        fn->paramBytes = (fn->paramBytes + 15) / 16 * 16;
        fn->localBytes = (fn->localBytes + 15) / 16 * 16;
        prog.functions[(size_t)i] = std::move(built);
        fn = nullptr;
        return true;
    }

    // The deepest stack of calls from function i; openStack is set if there is no bound.
    std::pair<size_t, size_t> depth(int i, std::vector<int>& state, std::vector<std::pair<size_t, size_t>>& memo) {
        if (state[(size_t)i] == 1) { openStack = true; return {0, 0}; }
        if (state[(size_t)i] == 2) return memo[(size_t)i];
        state[(size_t)i] = 1;
        std::pair<size_t, size_t> below{0, 0};
        for (int c : callees[(size_t)i]) {
            const auto d = depth(c, state, memo);
            below = {std::max(below.first, d.first), std::max(below.second, d.second)};
        }
        const PtxFunctionCode& f = prog.functions[(size_t)i];
        state[(size_t)i] = 2;
        return memo[(size_t)i] = {below.first + (size_t)f.paramBytes, below.second + (size_t)f.localBytes};
    }
};

}  // namespace

Ty ptxType(const std::string& n) {
    static const auto* m = new std::unordered_map<std::string, Ty>{
        {"b8", Ty::B8}, {"b16", Ty::B16}, {"b32", Ty::B32}, {"b64", Ty::B64}, {"u8", Ty::U8}, {"u16", Ty::U16}, {"u32", Ty::U32}, {"u64", Ty::U64},
        {"s8", Ty::S8}, {"s16", Ty::S16}, {"s32", Ty::S32}, {"s64", Ty::S64}, {"f16", Ty::F16}, {"bf16", Ty::BF16}, {"f32", Ty::F32}, {"f64", Ty::F64},
        {"pred", Ty::Pred}, {"f16x2", Ty::F16x2}, {"bf16x2", Ty::BF16x2}, {"u16x2", Ty::U16x2}, {"s16x2", Ty::S16x2}};
    const auto it = m->find(n);
    return it == m->end() ? Ty::None : it->second;
}
int tyBytes(Ty t) {
    switch (t) {
    case Ty::B8: case Ty::U8: case Ty::S8: case Ty::Pred: return 1;
    case Ty::B16: case Ty::U16: case Ty::S16: case Ty::F16: case Ty::BF16: return 2;
    case Ty::B32: case Ty::U32: case Ty::S32: case Ty::F32: case Ty::F16x2: case Ty::BF16x2: case Ty::U16x2:
    case Ty::S16x2: return 4;
    default: return 8;
    }
}

bool decodePtx(const std::shared_ptr<PtxModule>& module, const std::string& entry, PtxKernel& kernel, std::string& err) {
    const PtxModule::Function* f = module->function(entry);
    if (!f || !f->entry || !f->defined) { err = "PTX kernel not found: " + entry; return false; }
    auto prog = std::make_shared<PtxProgram>();
    prog->module = module;
    kernel = PtxKernel{};
    kernel.name = entry;
    err.clear();
    Decoder d{*module, *prog, kernel, err, {}, {}, {}, {}, {}};
    d.functionIndex(f);
    std::vector<std::vector<Decoder::Statement>> bodies;
    if (!d.collect(bodies)) return false;
    d.callees.resize(d.sources.size());
    for (size_t i = 0; i < bodies.size(); ++i) if (!d.function((int)i, bodies[i])) return false;
    for (const PtxOp& op : prog->code) if (op.op == Op::Alloca) d.openStack = true;
    std::vector<int> state(d.sources.size(), 0);
    std::vector<std::pair<size_t, size_t>> memo(d.sources.size());
    const auto need = d.depth(0, state, memo);
    prog->frameParamBytes = d.openStack ? std::max(kOpenStack, need.first) : need.first;
    prog->frameLocalBytes = d.openStack ? std::max(kOpenStack, need.second) : need.second;
    for (const PtxFormal& p : prog->functions[0].params) kernel.params.push_back({p.name, p.size, p.off});
    kernel.sharedBytes = prog->sharedBytes;
    kernel.program = prog;
    return true;
}

}  // namespace debug
}  // namespace vgre
