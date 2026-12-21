// C ABI wrapper around AFF3CT v4.8.0 `Decoder_polar_SC_fast_sys` and
// `Decoder_polar_SCL_fast_sys` (`int` bits, `float` LLRs).

#include <cstddef>
#include <cstdint>
#include <mipp.h>
#include <new>
#include <vector>

#include "Module/Decoder/Polar/SC/Decoder_polar_SC_fast_sys.hpp"
#include "Module/Decoder/Polar/SCL/Decoder_polar_SCL_fast_sys.hpp"

namespace
{
class ScWrapper final : public aff3ct::module::Decoder_polar_SC_fast_sys<int, float>
{
    mipp::vector<float> y_buf;
    mipp::vector<int> v_buf;

  public:
    ScWrapper(int k, int n, const std::vector<bool>& frozen)
      : aff3ct::module::Decoder_polar_SC_fast_sys<int, float>(k, n, frozen)
      , y_buf(static_cast<size_t>(n))
      , v_buf(static_cast<size_t>(n))
    {
    }

    void decode_cw(const float* llrs, uint8_t* out_x, size_t n)
    {
        std::copy(llrs, llrs + n, y_buf.data());
        this->_decode_siho_cw(y_buf.data(), v_buf.data(), 0);
        for (size_t i = 0; i < n; ++i)
        {
            out_x[i] = static_cast<uint8_t>(v_buf[i] != 0);
        }
    }
};

class SclWrapper final : public aff3ct::module::Decoder_polar_SCL_fast_sys<int, float>
{
    mipp::vector<float> y_buf;
    mipp::vector<int> v_buf;

  public:
    SclWrapper(int k, int n, int l, const std::vector<bool>& frozen)
      : aff3ct::module::Decoder_polar_SCL_fast_sys<int, float>(k, n, l, frozen)
      , y_buf(static_cast<size_t>(n))
      , v_buf(static_cast<size_t>(n))
    {
    }

    void decode_cw(const float* llrs, uint8_t* out_x, size_t n)
    {
        std::copy(llrs, llrs + n, y_buf.data());
        this->_decode_siho_cw(y_buf.data(), v_buf.data(), 0);
        for (size_t i = 0; i < n; ++i)
        {
            out_x[i] = static_cast<uint8_t>(v_buf[i] != 0);
        }
    }
};

std::vector<bool>
load_frozen(const uint8_t* frozen_ptr, size_t n)
{
    std::vector<bool> frozen(n);
    for (size_t i = 0; i < n; ++i)
    {
        frozen[i] = frozen_ptr[i] != 0;
    }
    return frozen;
}
} // namespace

extern "C" int
sc_engine_aff3ct_mipp_lanes_f32()
{
    return mipp::N<float>();
}

extern "C" void*
sc_engine_aff3ct_sc_new(int k, int n, const uint8_t* frozen_ptr)
{
    try
    {
        auto frozen = load_frozen(frozen_ptr, static_cast<size_t>(n));
        return new ScWrapper(k, n, frozen);
    }
    catch (...)
    {
        return nullptr;
    }
}

extern "C" void
sc_engine_aff3ct_sc_free(void* handle)
{
    delete static_cast<ScWrapper*>(handle);
}

extern "C" void
sc_engine_aff3ct_sc_decode_cw(void* handle, const float* llrs, uint8_t* out_x, size_t n)
{
    static_cast<ScWrapper*>(handle)->decode_cw(llrs, out_x, n);
}

extern "C" void*
sc_engine_aff3ct_scl_new(int k, int n, int l, const uint8_t* frozen_ptr)
{
    try
    {
        auto frozen = load_frozen(frozen_ptr, static_cast<size_t>(n));
        return new SclWrapper(k, n, l, frozen);
    }
    catch (...)
    {
        return nullptr;
    }
}

extern "C" void
sc_engine_aff3ct_scl_free(void* handle)
{
    delete static_cast<SclWrapper*>(handle);
}

extern "C" void
sc_engine_aff3ct_scl_decode_cw(void* handle, const float* llrs, uint8_t* out_x, size_t n)
{
    static_cast<SclWrapper*>(handle)->decode_cw(llrs, out_x, n);
}
