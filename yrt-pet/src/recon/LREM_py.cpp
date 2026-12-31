/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/recon/LREM.hpp"

#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

using namespace py::literals;

namespace yrt
{
void py_setup_lrem(py::module& m)
{
	auto c = py::class_<LREM>(m, "LREM");
	c.def("isLowRank", &LREM::isLowRank);
	c.def("isDualUpdate", &LREM::isDualUpdate);
	c.def("setUpdateH", &LREM::setUpdateH, "update_h"_a);
	c.def("setHBasis", &LREM::setHBasis, "h_basis"_a);

	c.def(
	    "setHBasisFromNumpy",
	    [](LREM& self, py::buffer& np_data)
	    {
		    const py::buffer_info buffer = np_data.request();

		    if (buffer.ndim != 2)
			    throw std::invalid_argument("HBasis must be 2D (rank x time).");

		    if (buffer.format != py::format_descriptor<float>::format())
			    throw std::invalid_argument("HBasis must be float32.");

		    auto* ptr = static_cast<float*>(buffer.ptr);
		    const size_t rank = static_cast<size_t>(buffer.shape[0]);
		    const size_t T = static_cast<size_t>(buffer.shape[1]);

		    self.getProjectorParams().HBasis.bind(ptr, rank, T);
	    },
	    "h_basis"_a, py::keep_alive<1, 2>()  // keep the buffer owner alive
	);

	c.def("getHBasisNumpy",
	      [](LREM& self)
	      {
		      // Array2DAlias<float>
		      const auto& H = self.getProjectorParams().HBasis;
		      // {rank, T}
		      const std::array<size_t, 2> dims = H.getDims();
		      const int R = static_cast<int>(dims[0]);
		      const int T = static_cast<int>(dims[1]);

		      if (R == 0 || T == 0)
		      {
			      throw std::runtime_error("HBasis not set (empty alias)");
		      }

		      pybind11::array_t<float> arr({R, T});  // C-contiguous
		      std::memcpy(arr.mutable_data(),        // copy all at once
		                  H.getRawPointer(),
		                  static_cast<size_t>(R * T) * sizeof(float));
		      return arr;  // copy
	      });
}
}  // namespace yrt
