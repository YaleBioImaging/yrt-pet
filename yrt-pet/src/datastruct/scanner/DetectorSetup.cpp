/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/scanner/DetectorSetup.hpp"

namespace yrt
{
Vector3D DetectorSetup::getPos(det_id_t id) const
{
	return {getXpos(id), getYpos(id), getZpos(id)};
}

Vector3D DetectorSetup::getOrient(det_id_t id) const
{
	return {getXorient(id), getYorient(id), getZorient(id)};
}

bool DetectorSetup::isDetectorAllowed(det_id_t id) const
{
	if (hasMask())
	{
		return mp_mask->isDetectorEnabled(id);
	}
	// Allow everything by default
	return true;
}

bool DetectorSetup::hasMask() const
{
	return mp_mask != nullptr;
}

DetectorMask& DetectorSetup::getMask()
{
	ASSERT(mp_mask != nullptr);
	return *mp_mask;
}

void DetectorSetup::addMask(const std::string& mask_fname)
{
	mp_mask = std::make_unique<DetectorMask>(mask_fname);
}
void DetectorSetup::addMask(const DetectorMask& mask)
{
	// Calls the copy constructor
	mp_mask = std::make_unique<DetectorMask>(mask);
}

}  // namespace yrt
