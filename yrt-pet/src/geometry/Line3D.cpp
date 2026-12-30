/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/geometry/Line3D.hpp"
#include "yrt-pet/geometry/Line3D_impl.inl"

namespace yrt
{
template Line3DBase<double> Line3DBase<float>::to() const;
template Line3DBase<float> Line3DBase<double>::to() const;

#ifndef __CUDACC__
template <typename TFloat>
std::ostream& operator<<(std::ostream& oss, const Line3DBase<TFloat>& l)
{
	oss << l.point1 << ", " << l.point2 << std::endl;
	return oss;
}

template std::ostream& operator<<(std::ostream& oss,
                                  const Line3DBase<double>& l);
template std::ostream& operator<<(std::ostream& oss,
                                  const Line3DBase<float>& l);
#endif

template class Line3DBase<double>;
template class Line3DBase<float>;

static_assert(std::is_trivially_constructible<Line3DBase<double>>());
static_assert(std::is_trivially_destructible<Line3DBase<double>>());
static_assert(std::is_trivially_copyable<Line3DBase<double>>());
static_assert(std::is_trivially_copy_constructible<Line3DBase<double>>());
static_assert(std::is_trivially_copy_assignable<Line3DBase<double>>());
static_assert(std::is_trivially_default_constructible<Line3DBase<double>>());
static_assert(std::is_trivially_move_assignable<Line3DBase<double>>());
static_assert(std::is_trivially_move_constructible<Line3DBase<double>>());

static_assert(std::is_trivially_constructible<Line3DBase<float>>());
static_assert(std::is_trivially_destructible<Line3DBase<float>>());
static_assert(std::is_trivially_copyable<Line3DBase<float>>());
static_assert(std::is_trivially_copy_constructible<Line3DBase<float>>());
static_assert(std::is_trivially_copy_assignable<Line3DBase<float>>());
static_assert(std::is_trivially_default_constructible<Line3DBase<float>>());
static_assert(std::is_trivially_move_assignable<Line3DBase<float>>());
static_assert(std::is_trivially_move_constructible<Line3DBase<float>>());

}  // namespace yrt
