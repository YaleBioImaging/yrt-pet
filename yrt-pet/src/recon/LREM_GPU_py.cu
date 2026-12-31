/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/recon/LREM_GPU.cuh"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_lrem_gpu(pybind11::module& m)
{
	auto c = py::class_<LREM_GPU, LREM, OSEM_GPU>(m, "LREM_GPU");
}
}  // namespace yrt
