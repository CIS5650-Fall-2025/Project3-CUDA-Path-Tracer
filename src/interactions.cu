#include "interactions.h"

#include "utilities.h"

#include <thrust/random.h>

__host__ __device__ glm::vec3 calculateRandomDirectionInHemisphere(
    glm::vec3 normal,
    thrust::default_random_engine &rng)
{
    thrust::uniform_real_distribution<float> u01(0, 1);

    float up = sqrt(u01(rng)); // cos(theta)
    float over = sqrt(1 - up * up); // sin(theta)
    float around = u01(rng) * TWO_PI;

    // Find a direction that is not the normal based off of whether or not the
    // normal's components are all equal to sqrt(1/3) or whether or not at
    // least one component is less than sqrt(1/3). Learned this trick from
    // Peter Kutz.

    glm::vec3 directionNotNormal;
    if (abs(normal.x) < SQRT_OF_ONE_THIRD)
    {
        directionNotNormal = glm::vec3(1, 0, 0);
    }
    else if (abs(normal.y) < SQRT_OF_ONE_THIRD)
    {
        directionNotNormal = glm::vec3(0, 1, 0);
    }
    else
    {
        directionNotNormal = glm::vec3(0, 0, 1);
    }

    // Use not-normal direction to generate two perpendicular directions
    glm::vec3 perpendicularDirection1 =
        glm::normalize(glm::cross(normal, directionNotNormal));
    glm::vec3 perpendicularDirection2 =
        glm::normalize(glm::cross(normal, perpendicularDirection1));

    return up * normal
        + cos(around) * over * perpendicularDirection1
        + sin(around) * over * perpendicularDirection2;
}

__host__ __device__ void scatterRay(
    PathSegment & pathSegment,
    glm::vec3 intersect,
    glm::vec3 normal,
    const Material &m,
    thrust::default_random_engine &rng)
{
    // TODO: implement this.
    // A basic implementation of pure-diffuse shading will just call the
    // calculateRandomDirectionInHemisphere defined above.
    pathSegment.remainingBounces--;
    if (pathSegment.remainingBounces <= 0) {
        pathSegment.color = glm::vec3(0.0f);
        return;
    }
    glm::vec3 inDir = glm::normalize(pathSegment.ray.direction);
    glm::vec3 N = (glm::dot(inDir, normal) < 0.0f) ? normal : -normal;

   
    if (m.hasReflective > 0.f) { //reflection
        glm::vec3 PerfectReflectionDir = glm::reflect(inDir, N);
        if (m.roughness == 0.f) { // perfect reflection
            pathSegment.ray.direction = glm::normalize(PerfectReflectionDir);
            pathSegment.ray.origin = intersect + 0.001f * pathSegment.ray.direction;
            pathSegment.color *= m.specular.color;
            return;
        }
        else{ // imperfect reflection
            glm::vec3 sampleDir = calculateRandomDirectionInHemisphere(N, rng);
            glm::vec3 outDir = glm::normalize(glm::mix(PerfectReflectionDir, sampleDir, m.roughness));
            pathSegment.ray.direction = outDir;
            pathSegment.ray.origin = intersect + 0.001f * pathSegment.ray.direction;
            pathSegment.color *= m.specular.color;
        }

    }
    else { // diffuse
        glm::vec3 outDir = calculateRandomDirectionInHemisphere(N, rng);
        pathSegment.ray.direction = glm::normalize(outDir);
        pathSegment.ray.origin = intersect + 0.001f * pathSegment.ray.direction;
        pathSegment.color *= m.color;
    }
}
