// Minimal standalone shim so AFF3CT v4.8.0 polar SC/SCL headers compile
// without linking StreamPU or CMake.
#ifndef SC_ENGINE_COMPARE_STREAMPU_SHIM_HPP_
#define SC_ENGINE_COMPARE_STREAMPU_SHIM_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace spu
{
namespace tools
{
class invalid_argument : public std::invalid_argument
{
  public:
    invalid_argument(const std::string& /*file*/,
                     const int /*line*/,
                     const std::string& /*func*/,
                     const std::string& message = "")
      : std::invalid_argument(message)
    {
    }
};

class length_error : public std::length_error
{
  public:
    length_error(const std::string& /*file*/,
                 const int /*line*/,
                 const std::string& /*func*/,
                 const std::string& message = "")
      : std::length_error(message)
    {
    }
};

class runtime_error : public std::runtime_error
{
  public:
    runtime_error(const std::string& /*file*/,
                  const int /*line*/,
                  const std::string& /*func*/,
                  const std::string& message = "")
      : std::runtime_error(message)
    {
    }
};

class logic_error : public std::logic_error
{
  public:
    logic_error(const std::string& /*file*/,
                const int /*line*/,
                const std::string& /*func*/,
                const std::string& message = "")
      : std::logic_error(message)
    {
    }
};

class unimplemented_error : public std::runtime_error
{
  public:
    unimplemented_error(const std::string& /*file*/,
                        const int /*line*/,
                        const std::string& /*func*/,
                        const std::string& message = "")
      : std::runtime_error(message)
    {
    }
};

inline bool
is_power_of_2(const int x)
{
    return x > 0 && (x & (x - 1)) == 0;
}

template<typename B>
constexpr B
bit_init()
{
    return static_cast<B>(1);
}

template<typename T>
inline T
saturate(const T val, const T min, const T max)
{
    return std::max(min, std::min(val, max));
}

template<typename T>
constexpr std::pair<T, T>
sat_vals()
{
    return { -std::numeric_limits<T>::max(), std::numeric_limits<T>::max() };
}

template<typename R>
constexpr R
init_LR()
{
    return static_cast<R>(1);
}

template<typename R>
constexpr R
init_LLR()
{
    return static_cast<R>(0);
}

template<typename O, typename I>
constexpr O
sgn(const I val)
{
    return static_cast<O>((static_cast<I>(0) < val) - (val < static_cast<I>(0)));
}

template<typename R>
inline R
div2(const R val)
{
    return static_cast<R>(val / static_cast<R>(2));
}

template<typename R>
inline R
div4(const R val)
{
    return static_cast<R>(val / static_cast<R>(4));
}

template<typename R>
inline R
div8(const R val)
{
    return static_cast<R>(val / static_cast<R>(8));
}

struct Bit_packer
{
    template<typename B>
    static inline void pack(const B* /*in*/, unsigned char* /*out*/, const int /*n*/, const size_t /*frames*/)
    {
        throw runtime_error(__FILE__, __LINE__, __func__, "Bit_packer::pack unused in shim");
    }

    template<typename B>
    static inline void unpack(const unsigned char* /*in*/, B* /*out*/, const int /*n*/, const size_t /*frames*/)
    {
        throw runtime_error(__FILE__, __LINE__, __func__, "Bit_packer::unpack unused in shim");
    }
};
} // namespace tools

namespace runtime
{
class Socket
{
};
class Task
{
  public:
    void set_replicability(const bool /*rep*/) {}
};
} // namespace runtime

namespace module
{
class Module
{
  protected:
    size_t n_frames = 1;
    size_t n_frames_per_wave = 1;
    std::string custom_name;
    std::vector<std::shared_ptr<spu::runtime::Task>> tasks;

  public:
    virtual ~Module() = default;

    void deep_copy(const Module& /*m*/) {}
    void set_name(const std::string& name) { this->custom_name = name; }
    void set_short_name(const std::string& /*name*/) {}
    void set_custom_name(const std::string& name) { this->custom_name = name; }
    const std::string& get_name() const { return this->custom_name; }
    size_t get_n_frames() const { return this->n_frames; }
    size_t get_n_frames_per_wave() const { return this->n_frames_per_wave; }
    void set_n_frames(const size_t n_frames) { this->n_frames = n_frames; }
    void set_n_frames_per_wave(const size_t n_frames_per_wave)
    {
        this->n_frames_per_wave = n_frames_per_wave;
    }
};
} // namespace module
} // namespace spu

#endif /* SC_ENGINE_COMPARE_STREAMPU_SHIM_HPP_ */
