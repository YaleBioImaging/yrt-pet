/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/Histogram3D.hpp"
#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace yrt
{
void py_setup_histogram3d(pybind11::module& m)
{
	auto c = py::class_<Histogram3D, Histogram>(m, "Histogram3D",
	                                            py::buffer_protocol());
	c.def_readonly("numZBin", &Histogram3D::numZBin);
	c.def_readonly("numPhi", &Histogram3D::numPhi);
	c.def_readonly("numR", &Histogram3D::numR);
	c.def_readonly("histoSize", &Histogram3D::histoSize);
	c.def_buffer(
	    [](Histogram3D& self) -> py::buffer_info
	    {
		    Array3DBase<float>& d = self.getData();
		    return py::buffer_info(d.getRawPointer(), sizeof(float),
		                           py::format_descriptor<float>::format(), 3,
		                           d.getDims(), d.getStrides());
	    });
	c.def("writeToFile", &Histogram3D::writeToFile, py::arg("fname"));
	c.def("getShape", [](const Histogram3D& self)
	      { return py::make_tuple(self.numZBin, self.numPhi, self.numR); });
	c.def("getData",
	      static_cast<const Array3DBase<float>& (Histogram3D::*)() const>(
	          &Histogram3D::getData),
	      py::return_value_policy::reference_internal);
	c.def("getBinIdFromCoords", &Histogram3D::getBinIdFromCoords, py::arg("r"),
	      py::arg("phi"), py::arg("z_bin"));
	c.def(
	    "getCoordsFromBinId",
	    [](const Histogram3D& self, size_t binId)
	    {
		    if (binId >= self.histoSize)
			    throw std::invalid_argument(
			        "The binId provided exceeds the size "
			        "permitted by the histogram");
		    coord_t r, phi, z_bin;
		    self.getCoordsFromBinId(binId, r, phi, z_bin);
		    return py::make_tuple(r, phi, z_bin);
	    },
	    py::arg("bin_id"));
	c.def(
	    "getDetPairFromCoords",
	    [](const Histogram3D& self, coord_t r, coord_t phi, coord_t z_bin)
	    {
		    if (r >= self.numR)
		    {
			    throw std::invalid_argument("The r coordinate given does not "
			                                "respect the histogram shape");
		    }
		    if (phi >= self.numPhi)
		    {
			    throw std::invalid_argument("The phi coordinate given does not "
			                                "respect the histogram shape");
		    }
		    if (z_bin >= self.numZBin)
		    {
			    throw std::invalid_argument("The z_bin coordinate given does "
			                                "not respect the histogram shape");
		    }
		    det_id_t d1, d2;
		    self.getDetPairFromCoords(r, phi, z_bin, d1, d2);
		    return py::make_tuple(d1, d2);
	    },
	    py::arg("r"), py::arg("phi"), py::arg("z_bin"));
	c.def(
	    "getDetPairFromBinId",
	    [](const Histogram3D& self, bin_t binId)
	    {
		    if (binId >= self.histoSize)
			    throw std::invalid_argument(
			        "The binId provided exceeds the size "
			        "permitted by the histogram");
		    auto [d1, d2] = self.getDetPairFromBinId(binId);
		    return py::make_tuple(d1, d2);
	    },
	    py::arg("bin_id"));
	c.def(
	    "getCoordsFromDetPair",
	    [](const Histogram3D& self, det_id_t d1, det_id_t d2)
	    {
		    coord_t r, phi, z_bin;
		    self.getCoordsFromDetPair(d1, d2, r, phi, z_bin);
		    return py::make_tuple(r, phi, z_bin);
	    },
	    py::arg("d1"), py::arg("d2"));
	c.def("getBinIdFromDetPair", &Histogram3D::getBinIdFromDetPair,
	      py::arg("d1"), py::arg("d2"));
	c.def("incrementProjection", &Histogram3D::incrementProjection,
	      py::arg("bin_id"), py::arg("inc_val"));
	c.def(
	    "getZ1Z2",
	    [](const Histogram3D& self, coord_t z_bin)
	    {
		    if (z_bin >= self.numZBin)
			    throw std::invalid_argument(
			        "The binId provided exceeds the size "
			        "permitted by the histogram");
		    coord_t z1, z2;
		    self.getZ1Z2(z_bin, z1, z2);
		    return py::make_tuple(z1, z2);
	    },
	    py::arg("z_bin"));

	auto c_owned =
	    py::class_<Histogram3DOwned, Histogram3D>(m, "Histogram3DOwned");
	c_owned.def(py::init<const Scanner&>(), py::arg("scanner"));
	c_owned.def(py::init<const Scanner&, std::string>(), py::arg("scanner"),
	            py::arg("fname"));
	c_owned.def("readFromFile", &Histogram3DOwned::readFromFile,
	            py::arg("fname"));
	c_owned.def("allocate", &Histogram3DOwned::allocate);

	auto c_alias =
	    py::class_<Histogram3DAlias, Histogram3D>(m, "Histogram3DAlias");
	c_alias.def(py::init<const Scanner&>(), py::arg("scanner"));
	c_alias.def("bind", &Histogram3DAlias::bind, py::arg("array3dfloat"));
	c_alias.def(
	    "bind",
	    [](Histogram3DAlias& self, py::buffer& np_data)
	    {
		    py::buffer_info buffer = np_data.request();
		    if (buffer.ndim != 3)
		    {
			    throw std::invalid_argument(
			        "The buffer given has to have 3 dimensions");
		    }
		    if (buffer.format != py::format_descriptor<float>::format())
		    {
			    throw std::invalid_argument(
			        "The buffer given has to have a float32 format");
		    }
		    std::vector<size_t> dims = {self.numZBin, self.numPhi, self.numR};
		    for (int i = 0; i < 3; i++)
		    {
			    if (buffer.shape[i] != static_cast<int>(dims[i]))
			    {
				    throw std::invalid_argument(
				        "The buffer shape does not match with the image "
				        "parameters");
			    }
		    }
		    static_cast<Array3DAlias<float>&>(self.getData())
		        .bind(reinterpret_cast<float*>(buffer.ptr), dims[0], dims[1],
		              dims[2]);
	    });
}
}  // namespace yrt
