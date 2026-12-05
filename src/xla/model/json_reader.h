// Minimal JSON reader for checkpoint metadata (Hugging Face config.json).
//
// Parses the full JSON grammar (objects, arrays, strings with escapes, numbers,
// true/false/null) into a small tree, plus the transformers v5 encoding of
// non-finite floats ({"__float__": "Infinity"}). Used by loaders that need values
// the GPT Config does not carry, e.g. Falcon-H1's per-layer µP multipliers, which
// are folded into the weights at load time.
#pragma once

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace vgre {
namespace xla {
namespace model {
namespace json {

struct Value {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;

    const Value* get(const std::string& key) const {
        if (kind != Object) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    // A number, or a transformers-encoded non-finite float; false otherwise.
    bool asNumber(double& out) const {
        if (kind == Number) { out = num; return true; }
        if (kind == Bool) { out = b ? 1.0 : 0.0; return true; }
        if (const Value* f = get("__float__"); f && f->kind == String) {
            if (f->str == "Infinity") { out = INFINITY; return true; }
            if (f->str == "-Infinity") { out = -INFINITY; return true; }
            if (f->str == "NaN") { out = NAN; return true; }
        }
        return false;
    }
};

class Parser {
public:
    explicit Parser(const std::string& s) : s_(s) {}
    bool parse(Value& v, std::string* err) {
        ws();
        if (!value(v, 0)) { if (err) *err = err_ + " at offset " + std::to_string(i_); return false; }
        ws();
        if (i_ != s_.size()) { if (err) *err = "trailing characters at offset " + std::to_string(i_); return false; }
        return true;
    }

private:
    const std::string& s_;
    size_t i_ = 0;
    std::string err_;

    void ws() { while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_; }
    bool fail(const char* m) { err_ = m; return false; }
    bool lit(const char* w) {
        size_t n = 0;
        while (w[n]) ++n;
        if (s_.compare(i_, n, w) != 0) return false;
        i_ += n;
        return true;
    }
    static void utf8(std::string& o, unsigned cp) {
        if (cp < 0x80) o += (char)cp;
        else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F));
        } else {
            o += (char)(0xF0 | (cp >> 18)); o += (char)(0x80 | ((cp >> 12) & 0x3F));
            o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F));
        }
    }
    bool hex4(unsigned& cp) {
        if (i_ + 4 > s_.size()) return fail("truncated \\u escape");
        cp = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++];
            cp <<= 4;
            if (c >= '0' && c <= '9') cp |= (unsigned)(c - '0');
            else if (c >= 'a' && c <= 'f') cp |= (unsigned)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') cp |= (unsigned)(c - 'A' + 10);
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool string(std::string& o) {
        if (i_ >= s_.size() || s_[i_] != '"') return fail("expected string");
        ++i_;
        while (i_ < s_.size() && s_[i_] != '"') {
            char c = s_[i_++];
            if ((unsigned char)c < 0x20) return fail("control character in string");
            if (c != '\\') { o += c; continue; }
            if (i_ >= s_.size()) return fail("truncated escape");
            c = s_[i_++];
            switch (c) {
                case '"': o += '"'; break;
                case '\\': o += '\\'; break;
                case '/': o += '/'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'u': {
                    unsigned cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00) {            // surrogate pair
                        unsigned lo;
                        if (!lit("\\u") || !hex4(lo) || lo < 0xDC00 || lo >= 0xE000) return fail("bad surrogate pair");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(o, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        if (i_ >= s_.size()) return fail("unterminated string");
        ++i_;
        return true;
    }
    bool number(Value& v) {
        const size_t start = i_;
        if (i_ < s_.size() && s_[i_] == '-') ++i_;
        if (lit("Infinity")) { v.kind = Value::Number; v.num = s_[start] == '-' ? -INFINITY : INFINITY; return true; }
        auto digits = [&]() { size_t n = 0; while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') { ++i_; ++n; } return n; };
        if (digits() == 0) return fail("bad number");
        if (i_ < s_.size() && s_[i_] == '.') { ++i_; if (digits() == 0) return fail("bad number"); }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
            if (digits() == 0) return fail("bad exponent");
        }
        v.kind = Value::Number;
        v.num = std::strtod(s_.c_str() + start, nullptr);
        return true;
    }
    bool value(Value& v, int depth) {
        if (depth > 256) return fail("nesting too deep");
        if (i_ >= s_.size()) return fail("unexpected end");
        const char c = s_[i_];
        if (c == '{') {
            ++i_; v.kind = Value::Object; ws();
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
            for (;;) {
                ws();
                std::string key;
                if (!string(key)) return false;
                ws();
                if (i_ >= s_.size() || s_[i_] != ':') return fail("expected ':'");
                ++i_; ws();
                Value child;
                if (!value(child, depth + 1)) return false;
                v.obj[key] = std::move(child);
                ws();
                if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
                if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++i_; v.kind = Value::Array; ws();
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
            for (;;) {
                ws();
                Value child;
                if (!value(child, depth + 1)) return false;
                v.arr.push_back(std::move(child));
                ws();
                if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
                if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.kind = Value::String; return string(v.str); }
        if (lit("true")) { v.kind = Value::Bool; v.b = true; return true; }
        if (lit("false")) { v.kind = Value::Bool; v.b = false; return true; }
        if (lit("null")) { v.kind = Value::Null; return true; }
        if (lit("NaN")) { v.kind = Value::Number; v.num = NAN; return true; }   // Python json.dumps output
        return number(v);
    }
};

inline bool parse(const std::string& text, Value& v, std::string* err = nullptr) { return Parser(text).parse(v, err); }

inline bool parseFile(const std::string& path, Value& v, std::string* err = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { if (err) *err = "cannot open " + path; return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    return parse(ss.str(), v, err);
}

}  // namespace json
}  // namespace model
}  // namespace xla
}  // namespace vgre
