/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/kinetic/SRTM.hpp"
#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <sstream>

namespace yrt
{

pybind11::array_t<double> fit_srtm_basis(
    pybind11::array_t<double> tac_all, pybind11::array_t<double> kin_p,
    pybind11::array_t<double> A_all, pybind11::array_t<double> B_all,
    pybind11::array_t<double> Rinv_Qt_all, pybind11::array_t<double> W,
    pybind11::array_t<double> Lambda, double alpha,
    pybind11::array_t<double> kappa_list, int num_threads)
{
	pybind11::buffer_info buf_tac_all = tac_all.request();
	pybind11::buffer_info buf_kin_p = kin_p.request();
	pybind11::buffer_info buf_A_all = A_all.request();
	pybind11::buffer_info buf_B_all = B_all.request();
	pybind11::buffer_info buf_Rinv_Qt_all = Rinv_Qt_all.request();
	pybind11::buffer_info buf_W = W.request();
	pybind11::buffer_info buf_Lambda = Lambda.request();
	pybind11::buffer_info buf_kappa_list = kappa_list.request();

	size_t num_pix = buf_tac_all.shape[1];
	int num_frames = buf_tac_all.shape[0];
	int num_kappa = buf_kappa_list.size;
	const int num_k = 3;

	if (buf_kin_p.ndim == 2 &&
	    (buf_kin_p.shape[0] != num_k ||
	     buf_kin_p.shape[1] != static_cast<long>(num_pix)))
	{
		throw std::runtime_error("kin_p matrix should have shape [P, X]");
	}
	if (buf_A_all.shape[0] != num_kappa || buf_A_all.shape[1] != num_frames ||
	    buf_A_all.shape[2] != 2)
	{
		std::stringstream err;
		err << "A matrix should have shape [K, T, 2] " << "([" << num_kappa
		    << ", " << num_frames << ", 2])";
		throw std::runtime_error(err.str());
	}
	if (buf_B_all.shape[0] != num_kappa || buf_B_all.shape[1] != num_k ||
	    buf_B_all.shape[2] != 2)
	{
		std::stringstream err;
		err << "B matrix should have shape [K, P, 2] " << "([" << num_kappa
		    << ", " << num_k << ", 2])";
		throw std::runtime_error(err.str());
	}
	if (buf_Rinv_Qt_all.shape[0] != num_kappa ||
	    buf_Rinv_Qt_all.shape[1] != 2 || buf_Rinv_Qt_all.shape[2] != 2)
	{
		std::stringstream err;
		err << "Rinv_Qt matrix should have shape [K, 2, 2] " << "(["
		    << num_kappa << ", 2, 2])";
		throw std::runtime_error(err.str());
	}
	if (buf_W.size != num_frames)
	{
		throw std::runtime_error("W matrix should have shape [T]");
	}
	if (buf_Lambda.ndim == 1 && buf_Lambda.size != num_k)
	{
		throw std::runtime_error("Lambda matrix should have shape [3]");
	}

	/* No pointer is passed, so NumPy will allocate the buffer */
	auto kin_out = pybind11::array_t<double>(
	    std::vector<ptrdiff_t>{3, static_cast<long>(num_pix)});
	pybind11::buffer_info buf_kin_out = kin_out.request();
	double* ptr_kin_out = static_cast<double*>(buf_kin_out.ptr);

	double* ptr_tac_all = static_cast<double*>(buf_tac_all.ptr);
	double* ptr_A_all = static_cast<double*>(buf_A_all.ptr);
	double* ptr_B_all = static_cast<double*>(buf_B_all.ptr);
	double* ptr_Rinv_Qt_all = static_cast<double*>(buf_Rinv_Qt_all.ptr);
	double* ptr_W = static_cast<double*>(buf_W.ptr);
	double* ptr_kappa_list = static_cast<double*>(buf_kappa_list.ptr);
	double* ptr_kin_p = nullptr;
	double* ptr_Lambda = nullptr;
	if (buf_kin_p.ndim == 2)
	{
		ptr_kin_p = static_cast<double*>(buf_kin_p.ptr);
		ptr_Lambda = static_cast<double*>(buf_Lambda.ptr);
	}

	solveSRTMBasis(ptr_tac_all, ptr_kin_out, ptr_kin_p, ptr_A_all, ptr_B_all,
	               ptr_Rinv_Qt_all, ptr_W, ptr_Lambda, alpha, ptr_kappa_list,
	               num_kappa, num_pix, num_frames, num_threads);

	return kin_out;
}

pybind11::array_t<double> fit_srtm2_basis(
    pybind11::array_t<double> tac_all, pybind11::array_t<double> kin_p,
    pybind11::array_t<double> A_all, pybind11::array_t<double> B_all,
    pybind11::array_t<double> A_n_inv_all, pybind11::array_t<double> W,
    pybind11::array_t<double> Lambda, double alpha, double k2p,
    pybind11::array_t<double> kappa_list, int num_threads)
{
	pybind11::buffer_info buf_tac_all = tac_all.request();
	pybind11::buffer_info buf_kin_p = kin_p.request();
	pybind11::buffer_info buf_A_all = A_all.request();
	pybind11::buffer_info buf_B_all = B_all.request();
	pybind11::buffer_info buf_A_n_inv_all = A_n_inv_all.request();
	pybind11::buffer_info buf_W = W.request();
	pybind11::buffer_info buf_Lambda = Lambda.request();
	pybind11::buffer_info buf_kappa_list = kappa_list.request();

	size_t num_pix = buf_tac_all.shape[1];
	int num_frames = buf_tac_all.shape[0];
	int num_kappa = buf_kappa_list.size;
	const int num_k = 2;

	if (buf_kin_p.ndim == 2 &&
	    (buf_kin_p.shape[0] != num_k ||
	     buf_kin_p.shape[1] != static_cast<long>(num_pix)))
	{
		throw std::runtime_error("kin_p matrix should have shape [P, X]");
	}
	if (buf_A_all.shape[0] != num_kappa || buf_A_all.shape[1] != num_frames)
	{
		std::stringstream err;
		err << "A matrix should have shape [K, T] " << "([" << num_kappa << ", "
		    << num_frames << "])";
		throw std::runtime_error(err.str());
	}
	if (buf_B_all.shape[0] != num_kappa || buf_B_all.shape[1] != num_k)
	{
		std::stringstream err;
		err << "B matrix should have shape [K, P] " << "([" << num_kappa << ", "
		    << num_k << "])";
		throw std::runtime_error(err.str());
	}
	if (buf_A_n_inv_all.shape[0] != num_kappa)
	{
		std::stringstream err;
		err << "A_n_inv matrix should have shape [K] " << "([" << num_kappa
		    << "])";
		throw std::runtime_error(err.str());
	}
	if (buf_W.size != num_frames)
	{
		throw std::runtime_error("W matrix should have shape [T]");
	}
	if (buf_Lambda.ndim == 1 && buf_Lambda.size != num_k)
	{
		throw std::runtime_error("Lambda matrix should have shape [3]");
	}

	/* No pointer is passed, so NumPy will allocate the buffer */
	auto kin_out = pybind11::array_t<double>(
	    std::vector<ptrdiff_t>{2, static_cast<long>(num_pix)});
	pybind11::buffer_info buf_kin_out = kin_out.request();
	double* ptr_kin_out = static_cast<double*>(buf_kin_out.ptr);

	double* ptr_tac_all = static_cast<double*>(buf_tac_all.ptr);
	double* ptr_A_all = static_cast<double*>(buf_A_all.ptr);
	double* ptr_B_all = static_cast<double*>(buf_B_all.ptr);
	double* ptr_A_n_inv_all = static_cast<double*>(buf_A_n_inv_all.ptr);
	double* ptr_W = static_cast<double*>(buf_W.ptr);
	double* ptr_kappa_list = static_cast<double*>(buf_kappa_list.ptr);
	double* ptr_kin_p = nullptr;
	double* ptr_Lambda = nullptr;
	if (buf_kin_p.ndim == 2)
	{
		ptr_kin_p = static_cast<double*>(buf_kin_p.ptr);
		ptr_Lambda = static_cast<double*>(buf_Lambda.ptr);
	}

	solveSRTM2Basis(ptr_tac_all, ptr_kin_out, ptr_kin_p, ptr_A_all, ptr_B_all,
	                ptr_A_n_inv_all, ptr_W, ptr_Lambda, alpha, k2p,
	                ptr_kappa_list, num_kappa, num_pix, num_frames,
	                num_threads);

	return kin_out;
}

pybind11::array_t<double> fit_srtm_basis_joint(
    pybind11::array_t<double> tac_all, pybind11::array_t<double> kin_p,
    pybind11::array_t<double> A_all, pybind11::array_t<double> B_all,
    pybind11::array_t<double> Rinv_Qt_all, pybind11::array_t<double> W,
    pybind11::array_t<double> Lambda, double alpha,
    pybind11::array_t<double> kappa_list, int num_threads)
{
	pybind11::buffer_info buf_tac_all = tac_all.request();
	pybind11::buffer_info buf_kin_p = kin_p.request();
	pybind11::buffer_info buf_A_all = A_all.request();
	pybind11::buffer_info buf_B_all = B_all.request();
	pybind11::buffer_info buf_Rinv_Qt_all = Rinv_Qt_all.request();
	pybind11::buffer_info buf_W = W.request();
	pybind11::buffer_info buf_Lambda = Lambda.request();
	pybind11::buffer_info buf_kappa_list = kappa_list.request();

	size_t num_pix = buf_tac_all.shape[2];
	int num_frames = buf_tac_all.shape[1];
	int num_kappa = buf_kappa_list.shape[1];
	const int num_k = 6;

	if (buf_kin_p.ndim == 2 &&
	    (buf_kin_p.shape[0] != num_k ||
	     buf_kin_p.shape[1] != static_cast<long>(num_pix)))
	{
		throw std::runtime_error("kin_p matrix should have shape [P, X]");
	}
	if (buf_A_all.shape[0] != num_kappa ||
	    buf_A_all.shape[1] != 2 * num_frames || buf_A_all.shape[2] != 4)
	{
		std::stringstream err;
		err << "A matrix should have shape [K, 2T, 4] " << "([" << num_kappa
		    << ", " << 2 * num_frames << ", 4])";
		throw std::runtime_error(err.str());
	}
	if (buf_B_all.shape[0] != num_kappa || buf_B_all.shape[1] != num_k ||
	    buf_B_all.shape[2] != 4)
	{
		std::stringstream err;
		err << "B matrix should have shape [K, P, 4] " << "([" << num_kappa
		    << ", " << num_k << ", 4])";
		throw std::runtime_error(err.str());
	}
	if (buf_Rinv_Qt_all.shape[0] != num_kappa ||
	    buf_Rinv_Qt_all.shape[1] != 4 || buf_Rinv_Qt_all.shape[2] != 4)
	{
		std::stringstream err;
		err << "Rinv_Qt matrix should have shape [K, 4, 4] " << "(["
		    << num_kappa << ", 4, 4])";
		throw std::runtime_error(err.str());
	}
	if (buf_W.size != 2 * num_frames)
	{
		throw std::runtime_error("W matrix should have shape [2T]");
	}
	if (buf_Lambda.ndim == 1 && buf_Lambda.size != num_k)
	{
		throw std::runtime_error("Lambda matrix should have shape [6]");
	}

	/* No pointer is passed, so NumPy will allocate the buffer */
	auto kin_out = pybind11::array_t<double>(
	    std::vector<ptrdiff_t>{num_k, static_cast<long>(num_pix)});
	pybind11::buffer_info buf_kin_out = kin_out.request();
	double* ptr_kin_out = static_cast<double*>(buf_kin_out.ptr);

	double* ptr_tac_all = static_cast<double*>(buf_tac_all.ptr);
	double* ptr_A_all = static_cast<double*>(buf_A_all.ptr);
	double* ptr_B_all = static_cast<double*>(buf_B_all.ptr);
	double* ptr_Rinv_Qt_all = static_cast<double*>(buf_Rinv_Qt_all.ptr);
	double* ptr_W = static_cast<double*>(buf_W.ptr);
	double* ptr_kappa_list = static_cast<double*>(buf_kappa_list.ptr);
	double* ptr_kin_p = nullptr;
	double* ptr_Lambda = nullptr;
	if (buf_kin_p.ndim == 2)
	{
		ptr_kin_p = static_cast<double*>(buf_kin_p.ptr);
		ptr_Lambda = static_cast<double*>(buf_Lambda.ptr);
	}

	solveSRTMBasisJoint(ptr_tac_all, ptr_kin_out, ptr_kin_p, ptr_A_all,
	                    ptr_B_all, ptr_Rinv_Qt_all, ptr_W, ptr_Lambda, alpha,
	                    ptr_kappa_list, num_kappa, num_pix, num_frames,
	                    num_threads);

	return kin_out;
}

void py_setup_srtm(pybind11::module& m)
{
	m.def("fit_srtm_basis", &fit_srtm_basis, "Fit SRTM model using bases");
	m.def("fit_srtm2_basis", &fit_srtm2_basis, "Fit SRTM2 model using bases");
	m.def("fit_srtm_basis_joint", &fit_srtm_basis_joint,
	      "Fit joint SRTM model using bases");
}

}  // namespace yrt
