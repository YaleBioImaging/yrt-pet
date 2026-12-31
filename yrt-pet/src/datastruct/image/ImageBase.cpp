/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/image/ImageBase.hpp"

namespace yrt
{

ImageBase::ImageBase(const ImageParams& imgParams) : m_params(imgParams) {}

const ImageParams& ImageBase::getParams() const
{
	return m_params;
}

void ImageBase::setParams(const ImageParams& newParams)
{
	m_params = newParams;
}

size_t ImageBase::unravel(int iz, int iy, int ix, frame_t it) const
{
	return ix + (iy + (iz + m_params.nz * it) * m_params.ny) * m_params.nx;
}

float ImageBase::getRadius() const
{
	return m_params.fovRadius;
}

}  // namespace yrt
