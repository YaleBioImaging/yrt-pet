/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/geometry/MultiRayGenerator.hpp"

#include "yrt-pet/datastruct/scanner/Scanner.hpp"
#include "yrt-pet/geometry/Constants.hpp"

namespace yrt
{

MultiRayGenerator::MultiRayGenerator(float thickness_z_i,
                                     float thickness_trans_i, float depth_i,
                                     bool isParallel_i, bool hasDepth_i)
    : thickness_z(thickness_z_i),
      thickness_trans(thickness_trans_i),
      depth(depth_i),
      isParallel(isParallel_i),
      hasDepth(hasDepth_i),
      vect_parrallel_to_z{0, 0, 1},
      vect_parrallel_to_trans1{},
      vect_parrallel_to_trans2{},
      currentLor(nullptr)
{
	isSingleRay = (thickness_trans <= 0 && thickness_z <= 0 && depth <= 0);
}

void MultiRayGenerator::setupGenerator(const Line3D& lor, const Vector3D& n1,
                                       const Vector3D& n2)
{
	currentLor = &lor;
	if (!isSingleRay)
	{
		vect_parrallel_to_trans1 =
		    n1.crossProduct(vect_parrallel_to_z).normalize();
		vect_parrallel_to_trans2 =
		    n2.crossProduct(vect_parrallel_to_z).normalize();
		if (hasDepth)
		{
			vect_n1 = n1;
			vect_n2 = n2;
		}
	}
}

Line3D MultiRayGenerator::getRandomLine(unsigned int& seed) const
{
	if (isSingleRay)
	{
		return *currentLor;
	}
	const float rand_i_1 =
	    static_cast<float>(rand_r(&seed)) / static_cast<float>(RAND_MAX) - 0.5f;
	const float rand_j_1 =
	    static_cast<float>(rand_r(&seed)) / static_cast<float>(RAND_MAX) - 0.5f;

	const float rand_i_2 =
	    (isParallel) ?
	        rand_i_1 :
	        (static_cast<float>(rand_r(&seed)) / static_cast<float>(RAND_MAX) -
	         0.5f);
	const float rand_j_2 =
	    (isParallel) ?
	        rand_j_1 :
	        (static_cast<float>(rand_r(&seed)) / static_cast<float>(RAND_MAX) -
	         0.5f);

	Vector3D pt1 = currentLor->point1 +
	               vect_parrallel_to_z * (rand_i_1 * thickness_z) +
	               vect_parrallel_to_trans1 * (rand_j_1 * thickness_trans);
	Vector3D pt2 = currentLor->point2 +
	               vect_parrallel_to_z * (rand_i_2 * thickness_z) -
	               vect_parrallel_to_trans2 * (rand_j_2 * thickness_trans);

	if (hasDepth)
	{
		const float rand_k_1 =
		    static_cast<float>(rand_r(&seed)) / static_cast<float>(RAND_MAX) -
		    0.5f;
		const float rand_k_2 =
		    static_cast<float>(rand_r(&seed)) / static_cast<float>(RAND_MAX) -
		    0.5f;
		pt1 += vect_n1 * rand_k_1 * depth;
		pt2 += vect_n2 * rand_k_2 * depth;
	}

	return Line3D{pt1, pt2};
}
}  // namespace yrt
