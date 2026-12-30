// PTX module parsing and module-scope variables — see include/vgre/debug/ptx_module.h.

#include "vgre/debug/ptx_module.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <unordered_map>

namespace vgre {
namespace debug {

namespace {

bool isIdent(char c) { return std::isalnum((unsigned char)c) || c == '_' || c == '$' || c == '%'; }

std::string trimmed(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

// Skips white space, then takes a directive / identifier / number, or one other character.
std::string token(const std::string& s, size_t& p) {
    while (p < s.size() && std::isspace((unsigned char)s[p])) ++p;
    const size_t b = p;
    if (p < s.size() && (s[p] == '.' || isIdent(s[p]))) {
        ++p;
        while (p < s.size() && isIdent(s[p])) ++p;
    } else if (p < s.size()) ++p;
    return s.substr(b, p - b);
}

// The end of the bracketed text whose opening character is at `p` (the index of its
// closing one), string literals aside; npos if it is not closed.
size_t closing(const std::string& s, size_t p) {
    int depth = 0;
    for (size_t i = p; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '"') {
            for (++i; i < s.size() && s[i] != '"'; ++i) if (s[i] == '\\') ++i;
        } else if (c == '(' || c == '{' || c == '[') ++depth;
        else if ((c == ')' || c == '}' || c == ']') && --depth == 0) return i;
    }
    return std::string::npos;
}

// The `;` that ends the statement at `p`, brackets and strings aside.
size_t statementEnd(const std::string& s, size_t p) {
    for (size_t i = p; i < s.size(); ++i) {
        const char c = s[i];
        if (c == ';') return i;
        if (c == '(' || c == '{' || c == '[') {
            i = closing(s, i);
            if (i == std::string::npos) return i;
        } else if (c == '"') {
            for (++i; i < s.size() && s[i] != '"'; ++i) if (s[i] == '\\') ++i;
        }
    }
    return std::string::npos;
}

size_t alignedUp(size_t n, size_t a) { return a ? (n + a - 1) / a * a : n; }

}  // namespace

int ptxTypeSize(const std::string& t) {
    if (t == "pred") return 1;
    if (t == "bf16") return 2;
    if (t == "f16x2" || t == "u16x2" || t == "s16x2" || t == "bf16x2" || t == "u8x4" || t == "s8x4") return 4;
    if (t == "texref" || t == "samplerref" || t == "surfref") return 8;
    if (t.size() < 2 || (t[0] != 'b' && t[0] != 'u' && t[0] != 's' && t[0] != 'f')) return 0;
    char* end = nullptr;
    const long bits = std::strtol(t.c_str() + 1, &end, 10);
    return *end == 0 && (bits == 8 || bits == 16 || bits == 32 || bits == 64 || bits == 128) ? (int)(bits / 8) : 0;
}

std::string ptxWithoutComments(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '"') {
            const size_t b = i;
            for (++i; i < s.size() && s[i] != '"'; ++i) if (s[i] == '\\') ++i;
            out.append(s, b, i - b + 1);
        } else if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
            if (i < s.size()) out += '\n';
        } else if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            out += ' ';
            for (i += 2; i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/'); ++i) if (s[i] == '\n') out += '\n';
            ++i;
        } else out += s[i];
    }
    return out;
}

size_t PtxModule::Declaration::bytes() const { return (size_t)ptxTypeSize(type) * count; }

// `[.align A] .type [.ptr [.space] [.align A]] name[<N>] [[dims]]…`, white space anywhere.
bool PtxModule::parseDeclaration(const std::string& s, Declaration& d) {
    d = Declaration{};
    size_t p = 0;
    while (true) {
        const std::string t = token(s, p);
        if (t.empty()) return false;
        if (t == ".align") {
            const size_t a = (size_t)std::strtoull(token(s, p).c_str(), nullptr, 0);
            if (!d.type.empty()) continue;     // `.ptr .align N` is about what it points to
            d.align = a;
        } else if (t == ".attribute") {        // `.attribute(.managed, …)`
            const size_t open = s.find('(', p), end = open == std::string::npos ? open : closing(s, open);
            if (end == std::string::npos) return false;
            p = end + 1;
        } else if (t[0] == '.') {
            if (ptxTypeSize(t.substr(1)) && d.type.empty()) d.type = t.substr(1);
        } else if (isIdent(t[0])) { d.name = t; break; }
        else return false;
    }
    if (d.type.empty()) return false;
    while (true) {
        const std::string t = token(s, p);
        if (t == "<") d.range = (int)std::strtol(token(s, p).c_str(), nullptr, 0);
        else if (t == "[") {
            const std::string n = token(s, p);
            d.array = true;
            if (n == "]") { d.unsized = true; d.count = 0; continue; }
            d.count *= (size_t)std::strtoull(n.c_str(), nullptr, 0);
        } else if (t != ">" && t != "]") break;
    }
    if (!d.align) d.align = (size_t)std::max(1, ptxTypeSize(d.type));
    return true;
}

// `… .type name[dims] [= initializer]` of a .global / .const variable. A statement can
// declare several: `.global .u32 a = 1, b[2];`.
bool PtxModule::parseVariable(const std::string& text, bool constant, bool external, std::string& err) {
    std::string rest = text, prefix;
    for (bool first = true; !rest.empty(); first = false) {
        // One declarator ends at a comma outside brackets.
        size_t end = 0;
        while (end < rest.size() && rest[end] != ',') {
            if (rest[end] == '{' || rest[end] == '(' || rest[end] == '[') end = closing(rest, end);
            if (end == std::string::npos) { err = "PTX: unclosed bracket in a variable: " + trimmed(text).substr(0, 80); return false; }
            ++end;
        }
        std::string one = rest.substr(0, end);
        rest = end < rest.size() ? rest.substr(end + 1) : std::string();
        const size_t eq = one.find('=');
        const std::string head = one.substr(0, eq);
        Declaration d;
        if (!parseDeclaration(first ? head : prefix + " " + head, d)) {
            err = "PTX: bad variable declaration: " + trimmed(head).substr(0, 80);
            return false;
        }
        if (first) prefix = ".align " + std::to_string(d.align) + " ." + d.type;
        const size_t elem = (size_t)ptxTypeSize(d.type);
        auto v = std::unique_ptr<Variable>(new Variable);
        v->name = d.name;
        v->align = d.align;
        v->constant = constant;
        v->external = external;
        if (eq != std::string::npos) {
            // Values in order, nested braces only grouping: numbers, `sym`, `sym+N`,
            // `generic(sym)+N`, and `0xFF00(sym+N)` for one byte of an address.
            size_t p = eq + 1;
            const std::string& s = one;
            const bool f32 = d.type == "f32", f64 = d.type == "f64";
            while (true) {
                std::string t = token(s, p);
                if (t.empty()) break;
                if (t == "{" || t == "}" || t == ",") continue;
                bool neg = false;
                while (t == "-" || t == "+") { neg ^= t == "-"; t = token(s, p); }
                const size_t at = v->init.size();
                v->init.resize(at + elem, 0);
                Relocation r;
                r.offset = at;
                r.bytes = (int)elem;
                const bool number = std::isdigit((unsigned char)t[0]) != 0;
                size_t q = p;
                if (number && token(s, q) == "(") {           // a mask over an address
                    const uint64_t mask = std::strtoull(t.c_str(), nullptr, 0);
                    while (r.shift < 56 && !((mask >> r.shift) & 0xff)) r.shift += 8;
                    p = q;
                    t = token(s, p);
                } else if (number) {
                    uint64_t bits = 0;
                    if (t.size() > 2 && t[0] == '0' && (t[1] == 'f' || t[1] == 'F' || t[1] == 'd' || t[1] == 'D')) {
                        bits = std::strtoull(t.c_str() + 2, nullptr, 16);
                        const bool wide = t[1] == 'd' || t[1] == 'D';
                        double x = 0;
                        if (wide) std::memcpy(&x, &bits, 8);
                        else { float f; const uint32_t u = (uint32_t)bits; std::memcpy(&f, &u, 4); x = f; }
                        if (neg) x = -x;
                        if (f32) { const float f = (float)x; uint32_t u; std::memcpy(&u, &f, 4); bits = u; }
                        else if (f64) std::memcpy(&bits, &x, 8);
                    } else if ((f32 || f64) && (p < s.size() && s[p] == '.')) {   // 1.5
                        char* e = nullptr;
                        double x = std::strtod(s.c_str() + (p - t.size()), &e);
                        p = (size_t)(e - s.c_str());
                        if (neg) x = -x;
                        if (f32) { const float f = (float)x; uint32_t u; std::memcpy(&u, &f, 4); bits = u; }
                        else std::memcpy(&bits, &x, 8);
                    } else {
                        bits = std::strtoull(t.c_str(), nullptr, 0);
                        if (f32) { const float f = neg ? -(float)bits : (float)bits; uint32_t u; std::memcpy(&u, &f, 4); bits = u; }
                        else if (f64) { const double x = neg ? -(double)bits : (double)bits; std::memcpy(&bits, &x, 8); }
                        else if (neg) bits = (uint64_t)0 - bits;
                    }
                    std::memcpy(v->init.data() + at, &bits, std::min<size_t>(elem, 8));
                    continue;
                }
                // An address.
                if (t == "generic") { token(s, p); t = token(s, p); }
                if (!isIdent(t[0])) { err = "PTX: bad initializer of '" + d.name + "'"; return false; }
                r.symbol = t;
                for (q = p; ; p = q) {                          // `)`, `+N`, `-N`, in any order
                    const std::string o = token(s, q);
                    if (o == ")") continue;
                    if (o != "+" && o != "-") break;
                    const int64_t n = std::strtoll(token(s, q).c_str(), nullptr, 0);
                    r.addend += o == "+" ? n : -n;
                }
                v->relocations.push_back(r);
            }
        }
        if (d.unsized) d.count = elem ? v->init.size() / elem : 0;
        v->size = elem * d.count;
        if (v->init.size() > v->size) { err = "PTX: too many initial values for '" + d.name + "'"; return false; }
        if (v->size == 0 && !external) v->size = 1;           // it still has an address
        const auto old = byName_.find(v->name);
        if (old != byName_.end() && !old->second->external) continue;   // a repeated (.weak) definition
        byName_[v->name] = v.get();
        variables_.push_back(std::move(v));
    }
    return true;
}

bool PtxModule::parse(std::string& err) {
    const std::string s = ptxWithoutComments(text_);
    size_t p = 0;
    auto lineAt = [&s](size_t q) { return 1 + (int)std::count(s.begin(), s.begin() + (std::ptrdiff_t)q, '\n'); };
    auto toLineEnd = [&](size_t q) { q = s.find('\n', q); return q == std::string::npos ? s.size() : q; };
    bool external = false;
    while (true) {
        const std::string t = token(s, p);
        if (t.empty()) return true;
        if (t == ".extern") { external = true; continue; }
        if (t == ".visible" || t == ".weak" || t == ".common" || t == ".internal") continue;
        if (t == ".target") {
            const size_t end = toLineEnd(p), sm = s.find("sm_", p);
            if (sm < end) smVersion_ = std::atoi(s.c_str() + sm + 3);
            p = end;
            continue;
        }
        if (t == ".version" || t == ".address_size" || t == ".file" || t == ".loc") { p = toLineEnd(p); continue; }
        if (t == ".section") {                                  // DWARF
            const size_t open = s.find('{', p), end = open == std::string::npos ? open : closing(s, open);
            if (end == std::string::npos) { err = "PTX: unclosed .section"; return false; }
            p = end + 1;
            continue;
        }
        if (t == ".entry" || t == ".func") {
            Function f;
            f.entry = t == ".entry";
            size_t q = p;
            std::string n = token(s, q);
            while (n == ".noreturn" || n == ".attribute") {
                if (n == ".attribute") { const size_t e = closing(s, s.find('(', q)); if (e == std::string::npos) break; q = e + 1; }
                n = token(s, q);
            }
            if (n == "(") {                                     // the return parameters
                const size_t e = closing(s, q - 1);
                if (e == std::string::npos) { err = "PTX: unclosed return parameters"; return false; }
                f.returns = s.substr(q, e - q);
                q = e + 1;
                n = token(s, q);
            }
            if (n.empty() || !isIdent(n[0])) { err = "PTX: a function without a name (line " + std::to_string(lineAt(p)) + ")"; return false; }
            f.name = n;
            size_t after = q;
            if (token(s, after) == "(") {
                const size_t e = closing(s, after - 1);
                if (e == std::string::npos) { err = "PTX: unclosed parameters of '" + n + "'"; return false; }
                f.params = s.substr(after, e - after);
                q = e + 1;
            }
            // Performance directives (.maxntid …) up to the body or the end of a declaration.
            const size_t stop = s.find_first_of("{;", q);
            if (stop == std::string::npos) { err = "PTX: missing body of '" + n + "'"; return false; }
            f.directives = s.substr(q, stop - q);
            p = stop + 1;
            if (s[stop] == '{') {
                const size_t e = closing(s, stop);
                if (e == std::string::npos) { err = "PTX: unclosed body of '" + n + "'"; return false; }
                f.defined = true;
                f.body = s.substr(stop + 1, e - stop - 1);
                f.bodyLine = lineAt(stop + 1);
                p = e + 1;
            }
            Function& have = functions_[f.name];
            if (!have.defined) have = std::move(f);
            external = false;
            continue;
        }
        const size_t end = statementEnd(s, p);
        if (end == std::string::npos) {
            // Text after the last statement (a trailing note, padding) is not a module's.
            if (t[0] != '.') return true;
            err = "PTX: unfinished " + t + " statement (line " + std::to_string(lineAt(p)) + ")";
            return false;
        }
        const std::string rest = s.substr(p, end - p);
        p = end + 1;
        if (t == ".global" || t == ".const") {
            if (!parseVariable(rest, t == ".const", external, err)) return false;
        } else if (t == ".shared") {
            Declaration d;
            if (!parseDeclaration(rest, d)) { err = "PTX: bad .shared declaration: " + trimmed(rest).substr(0, 80); return false; }
            SharedVariable& v = shared_[d.name];
            v.name = d.name;
            v.size = d.unsized ? 0 : d.bytes();
            v.align = d.align;
        } else if (t == ".alias") {
            size_t q = 0;
            const std::string a = token(rest, q);
            token(rest, q);
            aliases_[a] = token(rest, q);
        }                                                       // .pragma: nothing to do
        external = false;
    }
}

bool PtxModule::link(const std::vector<std::string>& modules, std::string& out, std::string& err) {
    struct Item { std::string text, name; bool external = false, weak = false, visible = false, defines = false, header = false; };
    std::vector<std::vector<Item>> all(modules.size());
    for (size_t m = 0; m < modules.size(); ++m) {
        const std::string s = ptxWithoutComments(modules[m]);
        const auto bad = [&](const std::string& what) { err = "PTX: module " + std::to_string(m + 1) + ": " + what; return false; };
        for (size_t p = 0;;) {
            while (p < s.size() && std::isspace((unsigned char)s[p])) ++p;
            if (p >= s.size() || s[p] == 0) break;
            const size_t start = p;
            Item item;
            std::string t = token(s, p);
            for (; t == ".extern" || t == ".visible" || t == ".weak" || t == ".common" || t == ".internal"; t = token(s, p)) {
                item.external |= t == ".extern";
                item.weak |= t == ".weak" || t == ".common";
                item.visible |= t != ".internal";
            }
            size_t end;
            if (t == ".version" || t == ".target" || t == ".address_size" || t == ".file" || t == ".loc") {
                item.header = t[1] != 'f' && t[1] != 'l';
                end = std::min(s.find('\n', p), s.size());
            } else if (t == ".section") {
                end = s.find('{', p);
                if (end != std::string::npos) end = closing(s, end);
                if (end == std::string::npos) return bad("unclosed .section");
                ++end;
            } else if (t == ".entry" || t == ".func") {
                size_t q = p;
                std::string n = token(s, q);
                while (n == ".noreturn" || n == ".attribute" || n == "(") {
                    if (n != ".noreturn") {                         // `.attribute(…)`, the return parameters
                        const size_t e = closing(s, n == "(" ? q - 1 : s.find('(', q));
                        if (e == std::string::npos) return bad("unclosed parentheses");
                        q = e + 1;
                    }
                    n = token(s, q);
                }
                item.name = n;
                item.visible |= t == ".entry";
                size_t stop = s.find_first_of("({;", q);
                if (stop != std::string::npos && s[stop] == '(') {
                    stop = closing(s, stop);
                    if (stop != std::string::npos) stop = s.find_first_of("{;", stop);
                }
                if (stop == std::string::npos) return bad("missing body of '" + n + "'");
                item.defines = s[stop] == '{';
                end = item.defines ? closing(s, stop) : stop;
                if (end == std::string::npos) return bad("unclosed body of '" + n + "'");
                ++end;
            } else {
                if (t.empty() || t[0] != '.') return bad("unexpected '" + t + "'");
                end = statementEnd(s, p);
                if (end == std::string::npos) return bad("unfinished " + t + " statement");
                if (t == ".global" || t == ".const" || t == ".shared") {
                    Declaration d;
                    if (!parseDeclaration(s.substr(p, end - p), d)) return bad("bad declaration '" + trimmed(s.substr(start, end - start)).substr(0, 80) + "'");
                    item.name = d.name;
                    item.defines = !item.external;
                }
                ++end;
            }
            item.text = s.substr(start, end - start);
            p = end;
            all[m].push_back(std::move(item));
        }
    }
    // Which module's definition of a visible name stands.
    std::map<std::string, std::pair<size_t, bool>> kept;           // name → module, weak
    std::map<std::string, size_t> locals;                          // a module-local name → its first module
    for (size_t m = 0; m < all.size(); ++m)
        for (const Item& i : all[m]) {
            if (!i.defines) continue;
            if (!i.visible) { locals.insert({i.name, m}); continue; }
            const auto have = kept.find(i.name);
            if (have == kept.end() || (have->second.second && !i.weak)) kept[i.name] = {m, i.weak};
            else if (!have->second.second && !i.weak) { err = "PTX: '" + i.name + "' is defined more than once"; return false; }
        }
    out.clear();
    for (size_t m = 0; m < all.size(); ++m) {
        std::map<std::string, std::string> renamed;
        for (const Item& i : all[m])
            if (i.defines && !i.visible && (kept.count(i.name) || locals[i.name] != m)) renamed[i.name] = i.name + "$m" + std::to_string(m + 1);
        for (const Item& i : all[m]) {
            if (i.header && m) continue;
            const auto have = kept.find(i.name);
            if (!i.name.empty() && have != kept.end() && !renamed.count(i.name)) {
                if (i.defines && i.visible && have->second.first != m) continue;
                if (i.external) continue;
            }
            if (renamed.empty()) out += i.text;
            else for (size_t p = 0; p < i.text.size();) {          // whole identifiers, outside strings
                const char c = i.text[p];
                size_t q = p + 1;
                if (c == '"') {
                    while (q < i.text.size() && i.text[q] != '"') q += i.text[q] == '\\' ? 2 : 1;
                    q = std::min(q + 1, i.text.size());
                } else if (isIdent(c)) while (q < i.text.size() && isIdent(i.text[q])) ++q;
                const std::string word = i.text.substr(p, q - p);
                const auto r = c == '"' ? renamed.end() : renamed.find(word);
                out += r == renamed.end() ? word : r->second;
                p = q;
            }
            out += '\n';
        }
    }
    return true;
}

PtxModule::Variable* PtxModule::variable(const std::string& name) const {
    const auto it = byName_.find(name);
    return it == byName_.end() ? nullptr : it->second;
}
const PtxModule::SharedVariable* PtxModule::shared(const std::string& name) const {
    const auto it = shared_.find(name);
    return it == shared_.end() ? nullptr : &it->second;
}
const PtxModule::Function* PtxModule::function(const std::string& name) const {
    const auto a = aliases_.find(name);
    const auto it = functions_.find(a == aliases_.end() ? name : a->second);
    return it == functions_.end() ? nullptr : &it->second;
}

void PtxModule::relocate(const Variable& v, uint8_t* to, const std::string* only) {
    for (const Relocation& r : v.relocations) {
        if (only && r.symbol != *only) continue;
        uint64_t at = 0;
        if (Variable* target = variable(r.symbol)) at = (uint64_t)(uintptr_t)address(*target);
        else if (const Function* f = function(r.symbol)) at = (uint64_t)(uintptr_t)f;   // what a call through it looks up
        at = (at + (uint64_t)r.addend) >> r.shift;
        std::memcpy(to + r.offset, &at, (size_t)std::min(r.bytes, 8));
    }
}

void PtxModule::initialize(Variable& v, uint8_t* to) {
    std::memset(to, 0, v.size);
    if (!v.init.empty()) std::memcpy(to, v.init.data(), v.init.size());
    v.memory.store(to, std::memory_order_release);              // before the relocations: it may point to itself
    relocate(v, to, nullptr);
}

uint8_t* PtxModule::address(Variable& v) {
    if (uint8_t* p = v.memory.load(std::memory_order_acquire)) return p;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (uint8_t* p = v.memory.load(std::memory_order_acquire)) return p;
    const size_t a = std::max<size_t>(v.align, 16);
    v.own.reset(new uint8_t[v.size + a]);
    initialize(v, reinterpret_cast<uint8_t*>(alignedUp((size_t)reinterpret_cast<uintptr_t>(v.own.get()), a)));
    return v.memory.load(std::memory_order_acquire);
}

bool PtxModule::bind(const std::string& name, void* memory, size_t size) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    Variable* v = variable(name);
    if (!v || !memory || size < v->size) return false;
    initialize(*v, static_cast<uint8_t*>(memory));
    v->own.reset();
    for (const auto& other : variables_)                        // pointers to where it was
        if (uint8_t* p = other->memory.load(std::memory_order_acquire)) relocate(*other, p, &name);
    return true;
}

std::shared_ptr<PtxModule> PtxModule::load(const std::string& ptx, std::string* err) noexcept {
    // Never destroyed: kernels are prepared and released during process teardown too.
    static std::mutex* mu = new std::mutex;
    static auto* known = new std::unordered_map<size_t, std::vector<std::weak_ptr<PtxModule>>>;
    try {
        const size_t key = std::hash<std::string>{}(ptx);
        std::lock_guard<std::mutex> lock(*mu);
        auto& same = (*known)[key];
        for (size_t i = 0; i < same.size();) {
            if (auto m = same[i].lock()) {
                if (m->text_ == ptx) return m;
                ++i;
            } else same.erase(same.begin() + (std::ptrdiff_t)i);
        }
        std::shared_ptr<PtxModule> m(new PtxModule);
        m->text_ = ptx;
        std::string why;
        if (!m->parse(why)) {
            if (same.empty()) known->erase(key);
            if (err) *err = why;
            return nullptr;
        }
        same.push_back(m);
        return m;
    } catch (...) {
        if (err) *err = "PTX: out of memory";
        return nullptr;
    }
}

}  // namespace debug
}  // namespace vgre
