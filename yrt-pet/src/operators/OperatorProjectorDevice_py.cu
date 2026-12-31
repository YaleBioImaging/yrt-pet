/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/OperatorProjectorDevice.cuh"
#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_operatorprojectordevice(py::module& m)
{
	auto c = py::class_<OperatorProjectorDevice, OperatorProjectorBase>(
	    m, "OperatorProjectorDevice");

	c.def("addTOF", &OperatorProjectorDevice::addTOF, "tof_width_ps"_a,
	      "tof_num_std"_a);
	c.def("addProjPSF", &OperatorProjectorDevice::addProjPSF,
	      "proj_psf_fname"_a);

	c.def_static(
	    "create",
	    [](const ProjectorParams& projParams, const BinIterator* binIter,
	       const std::vector<Constraint*>& constaints, size_t memAvailable)
	    {
		    return OperatorProjectorDevice::create(projParams, binIter,
		                                           constaints, nullptr, nullptr,
		                                           memAvailable);
	    },
	    "proj_params"_a, "bin_iter"_a,
	    "constraints"_a = std::vector<Constraint>(), "mem_available"_a = 0ull);

	c.def(
	    "applyA",
	    [](OperatorProjectorDevice& self, const ImageDevice* img,
	       ProjectionData* proj) { self.applyA(img, proj); },
	    py::arg("img"), py::arg("proj"));
	c.def(
	    "applyA",
	    [](OperatorProjectorDevice& self, const Image* img,
	       ProjectionData* proj) { self.applyA(img, proj); },
	    py::arg("img"), py::arg("proj"));
	c.def(
	    "applyA",
	    [](OperatorProjectorDevice& self, const ImageDevice* img,
	       ProjectionListDevice* proj) { self.applyA(img, proj); },
	    py::arg("img"), py::arg("proj"));
	c.def(
	    "applyA",
	    [](OperatorProjectorDevice& self, const Image* img,
	       ProjectionListDevice* proj) { self.applyA(img, proj); },
	    py::arg("img"), py::arg("proj"));

	c.def(
	    "applyAH",
	    [](OperatorProjectorDevice& self, const ProjectionData* proj,
	       Image* img) { self.applyAH(proj, img); },
	    py::arg("proj"), py::arg("img"));
	c.def(
	    "applyAH",
	    [](OperatorProjectorDevice& self, const ProjectionData* proj,
	       ImageDevice* img) { self.applyAH(proj, img); },
	    py::arg("proj"), py::arg("img"));
	c.def(
	    "applyAH",
	    [](OperatorProjectorDevice& self, const ProjectionListDevice* proj,
	       Image* img) { self.applyAH(proj, img); },
	    py::arg("proj"), py::arg("img"));
	c.def(
	    "applyAH",
	    [](OperatorProjectorDevice& self, const ProjectionListDevice* proj,
	       ImageDevice* img) { self.applyAH(proj, img); },
	    py::arg("proj"), py::arg("img"));

	c.def("getProjectionPropertyTypes",
	      &OperatorProjectorDevice::getProjectionPropertyTypes, "data_input"_a);

	c.def("setUpdaterLRUpdateH",
	      [](OperatorProjectorDevice& self, bool updateH)
	      {
		      auto* updater = self.getUpdaterDeviceWrapper();
		      if (updater == nullptr)
		      {
			      throw std::bad_cast();
		      }

		      auto updaterType = updater->getUpdaterType();
		      if (updaterType == UpdaterType::LR ||
		          updaterType == UpdaterType::LRDUALUPDATE)
		      {
			      updater->setUpdateH(updateH);
		      }
		      else
		      {
			      throw std::logic_error(
			          "Cannot set UpdateH on updaterType that is not LR");
		      }
	      });

	c.def("getUpdaterLRUpdateH",
	      [](OperatorProjectorDevice& self)
	      {
		      auto* updater = self.getUpdaterDeviceWrapper();
		      if (updater == nullptr)
		      {
			      throw std::bad_cast();
		      }
		      auto updaterType = updater->getUpdaterType();
		      if (updaterType == UpdaterType::LR ||
		          updaterType == UpdaterType::LRDUALUPDATE)
		      {
			      return updater->getUpdateH();
		      }
		      throw std::logic_error(
		          "Cannot get UpdateH on updaterType that is not LR");
	      });


	c.def(
	    "setUpdaterLRHBasis",
	    [](OperatorProjectorDevice& self, py::buffer& np_data)
	    {
		    py::buffer_info buffer = np_data.request();
		    if (buffer.ndim != 2)
		    {
			    throw std::invalid_argument(
			        "The buffer given has to have 2 dimensions");
		    }
		    if (buffer.format != py::format_descriptor<float>::format())
		    {
			    throw std::invalid_argument(
			        "The buffer given has to have a float32 format");
		    }

		    auto* updater = self.getUpdaterDeviceWrapper();
		    if (updater == nullptr)
		    {
			    throw std::bad_cast();
		    }

		    auto updaterType = updater->getUpdaterType();
		    if (updaterType == UpdaterType::LR ||
		        updaterType == UpdaterType::LRDUALUPDATE)
		    {
			    Array2DAlias<float> hBasis;
			    hBasis.bind(reinterpret_cast<float*>(buffer.ptr),
			                buffer.shape[0], buffer.shape[1]);
			    updater->setHBasis(hBasis);
		    }
		    else
		    {
			    throw std::logic_error(
			        "Cannot set HBasis on updaterType that is not LR");
		    }
	    },
	    py::arg("np_data"));

	c.def("getUpdaterLRHBasis",
	      [](OperatorProjectorDevice& self)
	      {
		      auto* updater = self.getUpdaterDeviceWrapper();
		      if (updater == nullptr)
		      {
			      throw std::bad_cast();
		      }
		      auto updaterType = updater->getUpdaterType();
		      if (updaterType == UpdaterType::LR ||
		          updaterType == UpdaterType::LRDUALUPDATE)
		      {
			      auto H = updater->getHBasis();
			      auto dims = H.getDims();
			      py::array_t<float> arr({dims[0], dims[1]});  // C-contiguous
			      std::memcpy(arr.mutable_data(),  // copy all at once
			                  H.getRawPointer(),
			                  static_cast<size_t>(dims[0] * dims[1]) *
			                      sizeof(float));
			      return arr;  // copy
		      }
		      throw std::logic_error(
		          "Cannot get HBasis on updaterType that is not LR");
	      });

	c.def(
	    "setUpdaterLRHBasisWrite",
	    [](OperatorProjectorDevice& self, py::buffer& np_data)
	    {
		    py::buffer_info buffer = np_data.request();
		    if (buffer.ndim != 2)
		    {
			    throw std::invalid_argument(
			        "The buffer given has to have 2 dimensions");
		    }
		    if (buffer.format != py::format_descriptor<float>::format())
		    {
			    throw std::invalid_argument(
			        "The buffer given has to have a float32 format");
		    }

		    auto* updater = self.getUpdaterDeviceWrapper();
		    if (updater == nullptr)
		    {
			    throw std::bad_cast();
		    }

		    auto updaterType = updater->getUpdaterType();
		    if (updaterType == UpdaterType::LR ||
		        updaterType == UpdaterType::LRDUALUPDATE)
		    {
			    Array2DAlias<float> hBasis;
			    hBasis.bind(reinterpret_cast<float*>(buffer.ptr),
			                buffer.shape[0], buffer.shape[1]);
			    updater->setHBasisWrite(hBasis);
		    }
		    else
		    {
			    throw std::logic_error(
			        "Cannot set HBasisWrite on updaterType that is not LR");
		    }
	    },
	    py::arg("np_data"));

	c.def("getUpdaterLRHBasisWrite",
	      [](OperatorProjectorDevice& self)
	      {
		      auto* updater = self.getUpdaterDeviceWrapper();
		      if (updater == nullptr)
		      {
			      throw std::bad_cast();
		      }
		      auto updaterType = updater->getUpdaterType();
		      if (updaterType == UpdaterType::LR ||
		          updaterType == UpdaterType::LRDUALUPDATE)
		      {
			      auto H = updater->getHBasisWrite();
			      auto dims = H.getDims();
			      py::array_t<float> arr({dims[0], dims[1]});  // C-contiguous
			      std::memcpy(arr.mutable_data(),  // copy all at once
			                  H.getRawPointer(),
			                  static_cast<size_t>(dims[0] * dims[1]) *
			                      sizeof(float));
			      return arr;  // copy
		      }
		      throw std::logic_error(
		          "Cannot get HBasisWrite on updaterType that is not LR");
	      });
}
}  // namespace yrt
