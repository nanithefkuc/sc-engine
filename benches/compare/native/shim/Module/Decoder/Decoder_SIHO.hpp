// Minimal `Decoder_SIHO` shim providing only the members accessed by
// AFF3CT `Decoder_polar_SC_fast_sys` and `Decoder_polar_SCL_fast_sys`.
#ifndef DECODER_SIHO_HPP_
#define DECODER_SIHO_HPP_

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <streampu.hpp>
#include <string>
#include <vector>

namespace aff3ct
{
namespace module
{
template<typename B = int, typename R = float>
class Decoder_SIHO : public spu::module::Module
{
  protected:
    const int K;
    const int N;
    bool auto_reset = true;
    std::vector<R> Y_N;

  public:
    Decoder_SIHO(const int K, const int N)
      : K(K)
      , N(N)
      , Y_N(static_cast<size_t>(N))
    {
    }

    virtual ~Decoder_SIHO() = default;

    int get_K() const { return this->K; }
    int get_N() const { return this->N; }
    bool is_auto_reset() const { return this->auto_reset; }
    void set_auto_reset(const bool auto_reset) { this->auto_reset = auto_reset; }

    virtual void set_n_frames(const size_t n_frames)
    {
        this->n_frames = n_frames;
    }
};
} // namespace module
} // namespace aff3ct

#endif /* DECODER_SIHO_HPP_ */
