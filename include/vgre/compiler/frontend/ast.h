// AST for VGRE's CUDA-C front-end (Track Z). Compact tagged nodes (no virtuals)
// so the PTX code generator can walk them with a simple switch. Owned by
// unique_ptr; produced by the parser, consumed by codegen.
#ifndef VGRE_COMPILER_FRONTEND_AST_H
#define VGRE_COMPILER_FRONTEND_AST_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vgre {
namespace compiler {
namespace frontend {

// A C scalar type plus pointer depth and const-ness (the subset we lower).
// A struct-valued type carries base==Struct and the struct's name; its size and
// member layout are resolved against the module's struct table.
struct Type {
    enum Base { Void, Bool, Char, Short, Int, Long, Float, Double, Struct, Half };
    Base base = Int;
    bool isUnsigned = false;
    int  ptr = 0;           // pointer depth: float* -> 1
    bool isConst = false;
    std::string structName; // when base == Struct
    std::string tparam;     // non-empty ⇒ an unsubstituted template type-parameter
                            // named `tparam` (e.g. `T`, `T*`). Resolved away by
                            // template instantiation before codegen ever sees it.

    bool isTemplateParam() const { return !tparam.empty(); }
    bool isPointer() const { return ptr > 0; }
    bool isStruct()  const { return base == Struct && ptr == 0; }
    bool isFloating() const { return ptr == 0 && (base == Float || base == Double); }
    // Size in bytes of one element (the pointee if a pointer, else the scalar).
    // Struct sizes are not known here — the codegen resolves them via the table.
    int elemBytes() const {
        switch (base) {
            case Void:   return 1;
            case Bool: case Char: return 1;
            case Short: case Half: return 2;
            case Int: case Float: return 4;
            case Long: case Double: return 8;
            case Struct: return 0;  // resolved from the struct table
        }
        return 4;
    }
};

// One parameter of a function template. `typename T` → isTypename=true, name="T".
// A non-type parameter `int N` → isTypename=false, name="N", type=int.
struct TemplateParam { bool isTypename = true; std::string name; Type type; };

// One explicit template argument at a call site: a type (`foo<float>()`) or a
// non-type constant value (`foo<4>()`).
struct TemplateArg { bool isType = true; Type type; int64_t value = 0; };

// A user struct definition (scalar members, natural alignment).
struct StructMember { Type type; std::string name; int offset = 0; };
struct StructDef {
    std::string name;
    std::vector<StructMember> members;
    int size = 0;
    const StructMember* find(const std::string& m) const {
        for (const auto& mm : members) if (mm.name == m) return &mm;
        return nullptr;
    }
};

// ── Expressions ───────────────────────────────────────────────────────────────
struct Expr {
    enum Kind { IntLit, FloatLit, Ident, Member, Index, Unary, Binary, Assign, Call, Cast, Ternary, StrLit };
    Kind kind;
    int line = 0, col = 0;

    int64_t     ival = 0;   // IntLit
    double      fval = 0;   // FloatLit
    bool        wide = false;  // IntLit: 64-bit (long); FloatLit: 64-bit (double)
    bool        u32 = false;   // IntLit: C types it `unsigned int` (u-suffixed or hex/octal,
                               // fits 32 bits, no l suffix) — e.g. the 0xffffffffu warp mask
    bool        u64 = false;   // IntLit: C types it `unsigned long long` (u-suffixed, or hex/
                               // octal, or beyond `long long`, and wider than 32 bits)
    std::string str;        // Ident name / Member field / Call callee / operator spelling
    Type        castType;   // Cast: the target type
    std::vector<TemplateArg> targs;   // Call: explicit template args `foo<float,4>(...)`
    std::vector<std::unique_ptr<Expr>> args;
    // Member: args[0]=object, str=field.  Index: args[0]=base, args[1]=index.
    // Unary: str=op, args[0].  Binary: str=op, args[0],args[1].
    // Assign: str=op ("="/"+="/…), args[0]=lhs, args[1]=rhs.  Call: str=callee, args=params.
    // Cast: args[0]=operand, castType=target.  Ternary: args[0]=cond,args[1]=then,args[2]=else.
    // StrLit: str=the decoded bytes (escapes resolved, adjacent literals joined);
    //         only valid as the format argument of device printf.
};

// The C type of an integer literal (set by the parser: int, unsigned int, long long or
// unsigned long long by its value, base and suffixes) — every tier types it this way.
inline Type intLiteralType(const Expr& e) {
    Type t;
    t.base = e.wide ? Type::Long : Type::Int;
    t.isUnsigned = e.u32 || e.u64;
    return t;
}
using ExprPtr = std::unique_ptr<Expr>;

// ── Statements ────────────────────────────────────────────────────────────────
struct Stmt {
    enum Kind { VarDecl, ExprStmt, If, For, While, DoWhile, Break, Continue,
                Switch, Case, Default, Block, Return, Empty };
    Kind kind;
    int line = 0, col = 0;

    Type        type;       // VarDecl: declared type (element type when arraySize > 0)
    std::string name;       // VarDecl: variable name
    bool        isShared = false;  // VarDecl: had __shared__
    bool        isExternShared = false;  // VarDecl: `extern __shared__ T name[];`
                                         // (dynamic shared, sized by the launch)
    int         arraySize = 0;     // VarDecl: 0 = scalar; >0 = total element count
    std::vector<int> arrayDims;    // VarDecl: per-dimension sizes ([N] or [N][M]…);
                                   // empty for a scalar. arraySize == product(dims).
    ExprPtr     expr;       // VarDecl init / ExprStmt / Return value / If & While condition

    std::vector<std::unique_ptr<Stmt>> body;      // Block stmts / loop body / If then-branch
    std::vector<std::unique_ptr<Stmt>> elseBody;  // If else-branch

    // For: init statement + condition + increment expression (+ body above).
    std::unique_ptr<Stmt> forInit;
    ExprPtr forCond;
    ExprPtr forIncr;
};
using StmtPtr = std::unique_ptr<Stmt>;

// ── Kernel / module ───────────────────────────────────────────────────────────
struct Param {
    Type type;
    std::string name;
};

struct Kernel {
    std::string name;
    Type returnType;              // void for __global__; the real type for __device__
    std::vector<Param> params;
    std::vector<StmtPtr> body;
    std::vector<TemplateParam> tparams;   // non-empty ⇒ a function template, only
                                          // compiled once instantiated (see parser)
    bool isGlobal = false;        // had __global__ (a kernel entry)
    bool isDevice = false;        // had __device__ (callable/inlinable from device code)
    bool isHost   = false;        // had __host__
    // A device-callable helper: an inlinable function usable from a kernel. A
    // __host__-only function (isHost && !isDevice && !isGlobal) is NOT one.
    bool isDeviceCallable() const { return !isGlobal && !(isHost && !isDevice); }
};

struct Module {
    std::vector<std::unique_ptr<Kernel>> kernels;
    std::vector<StructDef> structs;
    const StructDef* findStruct(const std::string& n) const {
        for (const auto& s : structs) if (s.name == n) return &s;
        return nullptr;
    }
};

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre

#endif  // VGRE_COMPILER_FRONTEND_AST_H
