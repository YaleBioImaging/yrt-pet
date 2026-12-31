/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/geometry/Vector3D.hpp"
#include "yrt-pet/geometry/Vector3D_impl.inl"

namespace yrt
{
template Vector3DBase<double> Vector3DBase<float>::to() const;
template Vector3DBase<float> Vector3DBase<double>::to() const;

#ifndef __CUDACC__
template <typename TFloat>
std::ostream& operator<<(std::ostream& oss, const Vector3DBase<TFloat>& v)
{
	oss << "(" << v.x << ", " << v.y << ", " << v.z << ")";
	return oss;
}

template std::ostream& operator<<(std::ostream& oss,
                                  const Vector3DBase<double>& v);
template std::ostream& operator<<(std::ostream& oss,
                                  const Vector3DBase<float>& v);
#endif

template class Vector3DBase<double>;
template class Vector3DBase<float>;

static_assert(std::is_trivially_constructible<Vector3DBase<double>>());
static_assert(std::is_trivially_destructible<Vector3DBase<double>>());
static_assert(std::is_trivially_copyable<Vector3DBase<double>>());
static_assert(std::is_trivially_copy_constructible<Vector3DBase<double>>());
static_assert(std::is_trivially_copy_assignable<Vector3DBase<double>>());
static_assert(std::is_trivially_default_constructible<Vector3DBase<double>>());
static_assert(std::is_trivially_move_assignable<Vector3DBase<double>>());
static_assert(std::is_trivially_move_constructible<Vector3DBase<double>>());

static_assert(std::is_trivially_constructible<Vector3DBase<float>>());
static_assert(std::is_trivially_destructible<Vector3DBase<float>>());
static_assert(std::is_trivially_copyable<Vector3DBase<float>>());
static_assert(std::is_trivially_copy_constructible<Vector3DBase<float>>());
static_assert(std::is_trivially_copy_assignable<Vector3DBase<float>>());
static_assert(std::is_trivially_default_constructible<Vector3DBase<float>>());
static_assert(std::is_trivially_move_assignable<Vector3DBase<float>>());
static_assert(std::is_trivially_move_constructible<Vector3DBase<float>>());

}  // namespace yrt
