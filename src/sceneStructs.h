#pragma once


#include <cuda_runtime.h>

#include "glm/glm.hpp"

#include <string>
#include <vector>

#ifndef USE_BVH
#define USE_BVH 1
#endif

#define BACKGROUND_COLOR (glm::vec3(0.0f))

enum GeomType
{
    SPHERE,
    CUBE,
    MESH
};

struct Ray
{
    glm::vec3 origin;
    glm::vec3 direction;
};

//loadgltf
struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
};

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};

struct LoadedTexture
{
    int width = 0;
    int height = 0;
    int comp = 0;
    std::vector<unsigned char> data;
};

struct Triangle
{
    glm::vec3 v0;
    glm::vec3 v1;
    glm::vec3 v2;

    glm::vec3 n0;
    glm::vec3 n1;
    glm::vec3 n2;

    glm::vec2 uv0;
    glm::vec2 uv1;
    glm::vec2 uv2;

    int materialId = -1;
};


struct Geom
{
    enum GeomType type;
    int materialid;
    glm::vec3 translation;
    glm::vec3 rotation;
    glm::vec3 scale;
    glm::mat4 transform;
    glm::mat4 inverseTransform;
    glm::mat4 invTranspose;

    int triStart = -1;
    int triEnd = -1;
    glm::vec3 bboxMin = glm::vec3(0.0f);
    glm::vec3 bboxMax = glm::vec3(0.0f);
    bool hasBoundingBox = false;

    int bvhNodeStart = -1;
    int bvhNodeCount = 0;
    int bvhRoot = -1;
    int bvhTriStart = -1;
    int bvhTriCount = 0;
};

struct Material
{
    glm::vec3 color;
    struct
    {
        float exponent;
        glm::vec3 color;
    } specular;
    float hasReflective;
    float hasRefractive;
    float indexOfRefraction;
    float emittance;
    float roughness;
    unsigned int textureID = 0;

    int textureWidth = 0;
    int textureHeight = 0;
    int textureIndex = -1;
};

struct Camera
{
    glm::ivec2 resolution;
    glm::vec3 position;
    glm::vec3 lookAt;
    glm::vec3 view;
    glm::vec3 up;
    glm::vec3 right;
    glm::vec2 fov;
    glm::vec2 pixelLength;

    float focalLength;
};

struct RenderState
{
    Camera camera;
    unsigned int iterations;
    int traceDepth;
    std::vector<glm::vec3> image;
    std::string imageName;
    std::vector<glm::vec3> albedoBuffer;
    std::vector<glm::vec3> normalBuffer;
};

struct PathSegment
{
    Ray ray;
    glm::vec3 color;
    int pixelIndex;
    int remainingBounces;
    float weight;
    int totalDepth;

    //denoise
    bool firstHit;  
};

// Use with a corresponding PathSegment to do:
// 1) color contribution computation
// 2) BSDF evaluation: generate a new ray
struct ShadeableIntersection
{
  float t;
  glm::vec3 surfaceNormal;
  int materialId;
  glm::vec3 intersectPoint;
  glm::vec2 uv;
};

struct BvhNode
{
    glm::vec3 bboxMin;
    glm::vec3 bboxMax;
    int left = -1;
    int right = -1;
    int triStart = -1;
    int triCount = 0;
};
