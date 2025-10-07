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

__host__ __device__ inline float SchlickReflectance(float cosTheta, float eta) {
    cosTheta = glm::clamp(cosTheta, 0.f, 1.f);
    float r0 = (1.f - eta) / (1.f + eta);
    r0 = r0 * r0;
    return r0 + (1.f - r0) * powf(1.f - cosTheta, 5.f);
}

__host__ __device__ inline bool russianRoulette(
    PathSegment& pathSegment,
    thrust::default_random_engine& rng,
    thrust::uniform_real_distribution<float>& u01)
{
    const int thresholdBounces = 3;

    int currDepth = pathSegment.totalDepth - pathSegment.remainingBounces;
    if (currDepth < thresholdBounces)
    {
        return true;
    }

    float luminance = dot(pathSegment.color, glm::vec3(0.2126f, 0.7152f, 0.0722f));
    float p = glm::clamp(luminance, 0.05f, 1.f);

    if (u01(rng) > p)
    {
        pathSegment.remainingBounces = 0;
        pathSegment.color = glm::vec3(0.0f);
        return false;
    }

    pathSegment.color /= p;
    return true;
}

__host__ __device__ inline bool isNearZero(const glm::vec3& v, float eps = 1e-6f)
{
    return (fabsf(v.x) < eps && fabsf(v.y) < eps && fabsf(v.z) < eps);
}

__host__ __device__ void scatterRay(
    PathSegment & pathSegment,
    glm::vec3 intersect,
    glm::vec3 normal,
    const Material &m,
    thrust::default_random_engine &rng,
    glm::vec3* dev_normals,
    glm::vec3* dev_albedo,
    int idx,
    int depth)
{
    // TODO: implement this.
    // A basic implementation of pure-diffuse shading will just call the
    // calculateRandomDirectionInHemisphere defined above.

    thrust::uniform_real_distribution<float> u01(0, 1);
    if (!russianRoulette(pathSegment, rng, u01)) return;
    pathSegment.remainingBounces--;
    if (pathSegment.remainingBounces <= 0) {
        pathSegment.color = glm::vec3(0.f);
        return;
    }

    glm::vec3 inDir = glm::normalize(pathSegment.ray.direction);
    bool entering = glm::dot(inDir, normal) < 0.f;
    glm::vec3 N = entering ? normal : -normal;

    if (m.hasRefractive > 0.f) {
        float etaI = entering ? 1.0f : m.indexOfRefraction;
        float etaT = entering ? m.indexOfRefraction : 1.f;
        float eta = etaI / etaT;
       
        float cosTheta = fmin(glm::dot(-inDir, N), 1.f);
        float sinTheta = sqrt(1.f - cosTheta * cosTheta);

        bool TotalInternalReflect = eta * sinTheta > 1.f;
        float rand = u01(rng);
        if (TotalInternalReflect || SchlickReflectance(cosTheta, eta) > rand) {
            glm::vec3 reflectedDir = glm::reflect(inDir, N);
            pathSegment.ray.direction = glm::normalize(reflectedDir);
            pathSegment.ray.origin = intersect + 0.01f * pathSegment.ray.direction;
            pathSegment.color *= m.specular.color;
            if (depth == 1) {
                dev_normals[pathSegment.pixelIndex] += N;
                dev_albedo[pathSegment.pixelIndex] += m.specular.color;
            }
        }
        else {
            glm::vec3 refractedDir = glm::refract(inDir, N, eta);
            if (glm::dot(refractedDir, refractedDir) > 0.f) {
                refractedDir = glm::normalize(refractedDir);
                pathSegment.ray.direction = refractedDir;
                pathSegment.ray.origin = intersect + 0.01f * refractedDir;
                pathSegment.color *= m.color;
                if (depth == 1) {
                    dev_normals[pathSegment.pixelIndex] += N;
                    dev_albedo[pathSegment.pixelIndex] += m.color;
                }
            }
            else {
                // Fallback: absorb
                pathSegment.remainingBounces = 0;
            }
        }
        return;
    }

    if (m.hasReflective > 0.f) {
        glm::vec3 perfectReflectionDir = glm::normalize(glm::reflect(inDir, N));

        glm::vec3 outDir = perfectReflectionDir;

        if (m.roughness > 0.f) {
            glm::vec3 sampleDir = calculateRandomDirectionInHemisphere(N, rng);
            outDir = glm::normalize(perfectReflectionDir + m.roughness * sampleDir);
        }

        if (glm::dot(outDir, N) > 0.f) {
            pathSegment.ray.direction = outDir;
            pathSegment.ray.origin = intersect + 0.01f * pathSegment.ray.direction;
            pathSegment.color *= m.specular.color;
            if (depth == 1) {
                dev_normals[pathSegment.pixelIndex] += N;
                dev_albedo[pathSegment.pixelIndex] += m.specular.color;
            }
            return;
        }
        else {
            //if scatter below the surface, absorb the ray
            pathSegment.remainingBounces = 0;
            return;
        }
    }
   
    //diffuse
    glm::vec3 color = m.color;
    if(!isNearZero(pathSegment.texColor)) {
        color = pathSegment.texColor;
    }

    glm::vec3 outDir = calculateRandomDirectionInHemisphere(N, rng);
    pathSegment.ray.direction = glm::normalize(outDir);
    pathSegment.ray.origin = intersect + 0.01f * pathSegment.ray.direction;
    pathSegment.color *= color;
    if (depth == 1) {
        dev_normals[pathSegment.pixelIndex] += N;
        dev_albedo[pathSegment.pixelIndex] += color;
    }
}