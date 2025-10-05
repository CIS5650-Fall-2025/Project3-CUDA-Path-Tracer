#include "intersections.h"

#include <cmath>

__host__ __device__ float boxIntersectionTest(
    Geom box,
    Ray r,
    glm::vec3 &intersectionPoint,
    glm::vec3 &normal,
    bool &outside)
{
    Ray q;
    q.origin    =                multiplyMV(box.inverseTransform, glm::vec4(r.origin   , 1.0f));
    q.direction = glm::normalize(multiplyMV(box.inverseTransform, glm::vec4(r.direction, 0.0f)));

    float tmin = -1e38f;
    float tmax = 1e38f;
    glm::vec3 tmin_n;
    glm::vec3 tmax_n;
    for (int xyz = 0; xyz < 3; ++xyz)
    {
        float qdxyz = q.direction[xyz];
        /*if (glm::abs(qdxyz) > 0.00001f)*/
        {
            float t1 = (-0.5f - q.origin[xyz]) / qdxyz;
            float t2 = (+0.5f - q.origin[xyz]) / qdxyz;
            float ta = glm::min(t1, t2);
            float tb = glm::max(t1, t2);
            glm::vec3 n;
            n[xyz] = t2 < t1 ? +1 : -1;
            if (ta > 0 && ta > tmin)
            {
                tmin = ta;
                tmin_n = n;
            }
            if (tb < tmax)
            {
                tmax = tb;
                tmax_n = n;
            }
        }
    }

    if (tmax >= tmin && tmax > 0)
    {
        outside = true;
        if (tmin <= 0)
        {
            tmin = tmax;
            tmin_n = tmax_n;
            outside = false;
        }
        intersectionPoint = multiplyMV(box.transform, glm::vec4(getPointOnRay(q, tmin), 1.0f));
        normal = glm::normalize(multiplyMV(box.invTranspose, glm::vec4(tmin_n, 0.0f)));
        return glm::length(r.origin - intersectionPoint);
    }

    return -1;
}


__host__ __device__ float sphereIntersectionTest(
    Geom sphere,
    Ray r,
    glm::vec3 &intersectionPoint,
    glm::vec3 &normal,
    bool &outside)
{
    float radius = .5;

    glm::vec3 ro = multiplyMV(sphere.inverseTransform, glm::vec4(r.origin, 1.0f));
    glm::vec3 rd = glm::normalize(multiplyMV(sphere.inverseTransform, glm::vec4(r.direction, 0.0f)));

    Ray rt;
    rt.origin = ro;
    rt.direction = rd;

    float vDotDirection = glm::dot(rt.origin, rt.direction);
    float radicand = vDotDirection * vDotDirection - (glm::dot(rt.origin, rt.origin) - powf(radius, 2));
    if (radicand < 0)
    {
        return -1;
    }

    float squareRoot = sqrt(radicand);
    float firstTerm = -vDotDirection;
    float t1 = firstTerm + squareRoot;
    float t2 = firstTerm - squareRoot;

    float t = 0;
    if (t1 < 0 && t2 < 0)
    {
        return -1;
    }
    else if (t1 > 0 && t2 > 0)
    {
        t = min(t1, t2);
        outside = true;
    }
    else
    {
        t = max(t1, t2);
        outside = false;
    }

    glm::vec3 objspaceIntersection = getPointOnRay(rt, t);

    intersectionPoint = multiplyMV(sphere.transform, glm::vec4(objspaceIntersection, 1.f));
    normal = glm::normalize(multiplyMV(sphere.invTranspose, glm::vec4(objspaceIntersection, 0.f)));

    return glm::length(r.origin - intersectionPoint);
}

__host__ __device__ bool intersectsAABB(
    glm::vec3& bboxMin,
    glm::vec3& bboxMax,
    glm::vec3& ro,
    glm::vec3& rd)
{
    float tmin = (bboxMin.x - ro.x) / rd.x;
    float tmax = (bboxMax.x - ro.x) / rd.x;
    if (tmin > tmax) {
        float tmp = tmin;
        tmin = tmax;
        tmax = tmp;
    }

    float tymin = (bboxMin.y - ro.y) / rd.y;
    float tymax = (bboxMax.y - ro.y) / rd.y;
    if (tymin > tymax) {
        float tmp = tymin;
        tymin = tymax;
        tymax = tmp;
    }

    if ((tmin > tymax) || (tymin > tmax)) {
        return false;
    }
    if (tymin > tmin) tmin = tymin;
    if (tymax < tmax) tmax = tymax;

    float tzmin = (bboxMin.z - ro.z) / rd.z;
    float tzmax = (bboxMax.z - ro.z) / rd.z;
    if (tzmin > tzmax) {
        float tmp = tzmin;
        tzmin = tzmax;
        tzmax = tmp;
    }

    if ((tmin > tzmax) || (tzmin > tmax)) {
        return false;
    }
    if (tzmin > tmin) tmin = tzmin;
    if (tzmax < tmax) tmax = tzmax;

    return tmax >= glm::max(tmin, 0.0f);
}

__host__ __device__ inline glm::vec3 sampleTexture(const GpuTexture& tex, glm::vec2 uv)
{
    if (!tex.data || tex.width <= 0 || tex.height <= 0)
        return glm::vec3(1.0f); // fallback color

    // Wrap UVs to [0, 1)
    uv.x = uv.x - floorf(uv.x);
    uv.y = uv.y - floorf(uv.y);

    // Flip V (optional, depending on your UV convention)
    uv.y = 1.0f - uv.y;

    // Convert to pixel indices
    int x = glm::clamp(int(uv.x * tex.width), 0, tex.width - 1);
    int y = glm::clamp(int(uv.y * tex.height), 0, tex.height - 1);

    int idx = (y * tex.width + x) * tex.comp;

    // Fetch texel
    float r = tex.data[idx] / 255.0f;
    float g = (tex.comp > 1) ? tex.data[idx + 1] / 255.0f : r;
    float b = (tex.comp > 2) ? tex.data[idx + 2] / 255.0f : r;

    return glm::vec3(r, g, b);
}

__host__ __device__ void triangleIntersectionTest(
    Triangle& tri,
    glm::vec3& ro,
    glm::vec3& rd,
    float& t_min,
    glm::vec3& hitPoint,
    glm::vec3& hitNormal,
    bool& found,
    float EPSILON,
    GpuTexture* dev_textures,
    glm::vec3& texColor)
{
    glm::vec3 A = tri.v0;
    glm::vec3 B = tri.v1;
    glm::vec3 C = tri.v2;

    glm::vec3 N = glm::normalize(glm::cross(B - A, C - A));
    float denom = glm::dot(N, rd);
    if (fabsf(denom) < EPSILON) return;

    float t = glm::dot(N, A - ro) / denom;
    if (t <= EPSILON || t >= t_min) return;

    glm::vec3 P = ro + t * rd;

    float areaABC = glm::length(glm::cross(B - A, C - A));
    if (areaABC <= EPSILON) return;
    float areaPBC = glm::length(glm::cross(B - P, C - P));
    float areaPCA = glm::length(glm::cross(C - P, A - P));
    float areaPAB = glm::length(glm::cross(A - P, B - P));

    float alpha = areaPBC / areaABC;
    float beta = areaPCA / areaABC;
    float gamma = areaPAB / areaABC;

    if (alpha >= -EPSILON && beta >= -EPSILON && gamma >= -EPSILON &&
        alpha <= 1.0f + EPSILON && beta <= 1.0f + EPSILON && gamma <= 1.0f + EPSILON &&
        fabsf(alpha + beta + gamma - 1.0f) <= EPSILON)
    {
        t_min = t;
        hitPoint = P;
        hitNormal = glm::normalize(alpha * tri.n0 + beta * tri.n1 + gamma * tri.n2);
        
        //glm::vec2 uv = alpha * tri.uv0
        glm::vec3 c0 = sampleTexture(dev_textures[0], tri.uv0);
        glm::vec3 c1 = sampleTexture(dev_textures[0], tri.uv1);
        glm::vec3 c2 = sampleTexture(dev_textures[0], tri.uv2);
        texColor = alpha * c0 + beta * c1 + gamma * c2;

        found = true;
    }
}

__host__ __device__ float meshIntersectionTest(
    Geom mesh,
    Ray r,
    glm::vec3& intersectionPoint,
    glm::vec3& normal,
    bool& outside,
    Triangle* dev_triangles,
    BvhNode* bvhNodes,
    int* bvhTriIndices,
    glm::vec3& texColor,
    GpuTexture* dev_textures)
{
    if (dev_triangles == nullptr)
    {
        return -1.f;
    }


    glm::vec3 ro = multiplyMV(mesh.inverseTransform, glm::vec4(r.origin, 1.0f));
    glm::vec3 rd = glm::normalize(multiplyMV(mesh.inverseTransform, glm::vec4(r.direction, 0.0f)));

    if (mesh.hasBoundingBox) {
        if (!intersectsAABB(mesh.bboxMin, mesh.bboxMax, ro, rd)) {
            return -1.f;
        }
    }

    float t_min = FLT_MAX;
    glm::vec3 hitPoint(0.f);
    glm::vec3 hitNormal(0.f);
    bool found = false;
    float EPSILON = 0.0001f;

#if USE_BVH
    if (mesh.bvhRoot >= 0 && bvhNodes != nullptr && bvhTriIndices != nullptr)
    {
        int stack[128];
        int stackPtr = 0;
        stack[stackPtr++] = mesh.bvhRoot;

        while (stackPtr > 0)
        {
            int nodeIdx = stack[--stackPtr];
            
            BvhNode& node = bvhNodes[nodeIdx];

            if (!intersectsAABB(node.bboxMin, node.bboxMax, ro, rd))
            {
                continue;
            }

            if (node.triCount > 0)
            {
                for (int i = 0; i < node.triCount; ++i)
                {
                    triangleIntersectionTest(
                        dev_triangles[bvhTriIndices[node.triStart + i]],
                        ro,
                        rd,
                        t_min,
                        hitPoint,
                        hitNormal,
                        found,
                        EPSILON,
                        dev_textures,
                        texColor);
                }
            }
            else
            {
                if (node.left >= 0 && stackPtr < 128)
                {
                    stack[stackPtr++] = node.left;
                }
                if (node.right >= 0 && stackPtr < 128)
                {
                    stack[stackPtr++] = node.right;
                }
            }
        }

    }
    else
#endif
    {
        for (int i = mesh.triStart; i < mesh.triEnd; ++i)
        {
            triangleIntersectionTest(
                dev_triangles[i],
                ro,
                rd,
                t_min,
                hitPoint,
                hitNormal,
                found,
                EPSILON,
                dev_textures,
                texColor);
        }
    }

    if (!found) return -1.f;
    
    intersectionPoint = multiplyMV(mesh.transform, glm::vec4(hitPoint, 1.0f));
    normal = glm::normalize(multiplyMV(mesh.invTranspose, glm::vec4(hitNormal, 0.0f)));

    outside = (glm::dot(r.direction, normal) < 0.0f);

    return glm::length(r.origin - intersectionPoint);
}
