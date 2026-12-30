#ifndef VGRE_DEBUG_PTX_MODULE_H
#define VGRE_DEBUG_PTX_MODULE_H
// ─────────────────────────────────────────────────────────────────────────────
// A parsed PTX module: its functions, and the memory of its module-scope
// `.global` / `.const` variables (`__device__` and `__constant__` variables, string
// literals, tables of pointers).
//
// A module is shared by everything that holds the same PTX text: the kernels
// prepared from it and the API that lets the host reach its variables
// (cudaGetSymbolAddress, cuModuleGetGlobal), so all of them see one memory.
// ─────────────────────────────────────────────────────────────────────────────

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace vgre {
namespace debug {

class PtxModule {
public:
    // An address inside a variable's initial value: `sym + addend`, of which
    // `bytes` bytes from bit `shift` on are stored at `offset`.
    struct Relocation {
        size_t offset = 0;
        std::string symbol;
        int64_t addend = 0;
        int bytes = 8;
        int shift = 0;
    };
    struct Variable {
        std::string name;
        size_t size = 0;
        size_t align = 1;
        bool constant = false;                 // `.const` space
        bool external = false;                 // `.extern`: defined by another module
        std::vector<uint8_t> init;             // empty: zero
        std::vector<Relocation> relocations;
        // Where it lives; null until it is first used or bound.
        std::atomic<uint8_t*> memory{nullptr};
        std::unique_ptr<uint8_t[]> own;
    };
    // `.shared` at module scope (what nvcc makes of a `__shared__` variable).
    struct SharedVariable {
        std::string name;
        size_t size = 0;                       // 0: sized by the launch (`extern __shared__`)
        size_t align = 1;
    };
    struct Function {
        std::string name;
        bool entry = false;
        bool defined = false;                  // false: a declaration
        std::string returns, params, body;     // the texts between the parentheses / braces
        int bodyLine = 1;                      // line of the body's first character
        std::string directives;                // `.maxntid 128` … between the parameters and the body
    };

    // The module of this text, parsed on the first call and shared by later ones for
    // as long as somebody holds it. Null, with the reason in `err`, if it is malformed.
    static std::shared_ptr<PtxModule> load(const std::string& ptx, std::string* err = nullptr) noexcept;

    // One module's text out of several, as a linker does it: `.extern` declarations meet
    // their definitions, of several `.weak` ones the first is kept, and symbols local to
    // a module are renamed where two modules use the same name. False, with the reason, if
    // a module is malformed or a symbol is defined twice.
    static bool link(const std::vector<std::string>& modules, std::string& out, std::string& err);

    const std::vector<std::unique_ptr<Variable>>& variables() const { return variables_; }
    int smVersion() const { return smVersion_; }               // `.target sm_70`: 70; 0 if it names none
    Variable* variable(const std::string& name) const;
    const SharedVariable* shared(const std::string& name) const;
    const Function* function(const std::string& name) const;   // follows `.alias`

    // The variable's memory, allocated and initialized at the first call.
    uint8_t* address(Variable& v);
    // Lets the variable live at `memory` (`size` bytes at least), which gets its initial
    // value. False if the module does not define such a variable.
    bool bind(const std::string& name, void* memory, size_t size);

    // Splits `.type`-ish declaration text; used for module and function scope alike.
    struct Declaration {
        std::string name, type;
        size_t align = 0, count = 1;
        bool array = false, unsized = false;
        int range = 0;                         // `%r<N>`: N registers
        size_t bytes() const;
    };
    static bool parseDeclaration(const std::string& text, Declaration& out);

private:
    PtxModule() = default;
    bool parse(std::string& err);
    bool parseVariable(const std::string& text, bool constant, bool external, std::string& err);
    void initialize(Variable& v, uint8_t* to);
    void relocate(const Variable& v, uint8_t* to, const std::string* only);

    std::string text_;
    int smVersion_ = 0;
    std::vector<std::unique_ptr<Variable>> variables_;
    std::map<std::string, Variable*> byName_;
    std::map<std::string, SharedVariable> shared_;
    std::map<std::string, Function> functions_;
    std::map<std::string, std::string> aliases_;
    std::recursive_mutex mutex_;               // variable memory
};

// Size in bytes of a PTX fundamental type without its dot ("u32" → 4); 0 if it is none.
int ptxTypeSize(const std::string& type);
// Cuts `// …` and `/* … */`, keeping line breaks.
std::string ptxWithoutComments(const std::string& text);

}  // namespace debug
}  // namespace vgre

#endif  // VGRE_DEBUG_PTX_MODULE_H
