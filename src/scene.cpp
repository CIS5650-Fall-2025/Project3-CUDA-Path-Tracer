#include "scene.h"

#include "utilities.h"

#define TINYGLTF_IMPLEMENTATION
#include "../external/include/tiny_gltf.h"

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtx/string_cast.hpp>
#include "json.hpp"

#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <limits>
#include <utility>
#include <GL/glew.h> 

using namespace std;
using json = nlohmann::json;


#if USE_BVH
    constexpr int BVH_LEAF_TRIANGLE_COUNT = 4;

    glm::vec3 triangleCentroid(const Triangle& tri)
    {
        return (tri.v0 + tri.v1 + tri.v2) / 3.0f;
    }

    void computeBounds(
        const std::vector<Triangle>& triangles,
        const std::vector<int>& indices,
        int start,
        int end,
        glm::vec3& outMin,
        glm::vec3& outMax)
    {
        glm::vec3 bmin(std::numeric_limits<float>::max());
        glm::vec3 bmax(std::numeric_limits<float>::lowest());
        for (int i = start; i < end; ++i)
        {
            const Triangle& tri = triangles[indices[i]];
            bmin = glm::min(bmin, glm::min(glm::min(tri.v0, tri.v1), tri.v2));
            bmax = glm::max(bmax, glm::max(glm::max(tri.v0, tri.v1), tri.v2));
        }
        outMin = bmin;
        outMax = bmax;
    }

    void computeCentroidBounds(
        const std::vector<Triangle>& triangles,
        const std::vector<int>& indices,
        int start,
        int end,
        glm::vec3& outMin,
        glm::vec3& outMax)
    {
        glm::vec3 cmin(std::numeric_limits<float>::max());
        glm::vec3 cmax(std::numeric_limits<float>::lowest());
        for (int i = start; i < end; ++i)
        {
            const glm::vec3 centroid = triangleCentroid(triangles[indices[i]]);
            cmin = glm::min(cmin, centroid);
            cmax = glm::max(cmax, centroid);
        }
        outMin = cmin;
        outMax = cmax;
    }

    int buildMeshBVH(
        const std::vector<Triangle>& triangles,
        std::vector<int>& triIndices,
        int start,
        int end,
        std::vector<BvhNode>& outNodes)
    {
        BvhNode node;
        node.left = -1;
        node.right = -1;
        node.triStart = start;
        node.triCount = end - start;

        computeBounds(triangles, triIndices, start, end, node.bboxMin, node.bboxMax);

        int nodeIndex = static_cast<int>(outNodes.size());
        outNodes.push_back(node);

        if (node.triCount <= BVH_LEAF_TRIANGLE_COUNT)
        {
            return nodeIndex;
        }

        glm::vec3 centroidMin, centroidMax;
        computeCentroidBounds(triangles, triIndices, start, end, centroidMin, centroidMax);
        glm::vec3 extent = centroidMax - centroidMin;
        int axis = 0;
        if (extent.y > extent.x && extent.y >= extent.z) axis = 1;
        else if (extent.z > extent.x && extent.z >= extent.y) axis = 2;

        float splitPos = 0.5f * (centroidMin[axis] + centroidMax[axis]);

        int mid = start;
        for (int i = start; i < end; ++i)
        {
            const glm::vec3 centroid = triangleCentroid(triangles[triIndices[i]]);
            if (centroid[axis] < splitPos)
            {
                std::swap(triIndices[i], triIndices[mid]);
                ++mid;
            }
        }

        if (mid == start || mid == end)
        {
            mid = start + node.triCount / 2;
        }

        int leftChild = buildMeshBVH(triangles, triIndices, start, mid, outNodes);
        int rightChild = buildMeshBVH(triangles, triIndices, mid, end, outNodes);

        outNodes[nodeIndex].left = leftChild;
        outNodes[nodeIndex].right = rightChild;
        outNodes[nodeIndex].triStart = -1;
        outNodes[nodeIndex].triCount = 0;

        return nodeIndex;
    }
#endif



Scene::Scene(string filename)
{
    cout << "Reading scene from " << filename << " ..." << endl;
    cout << " " << endl;
    auto ext = filename.substr(filename.find_last_of('.'));
    if (ext == ".json")
    {
        loadFromJSON(filename);
        return;
    }
    else
    {
        cout << "Couldn't read from " << filename << endl;
        exit(-1);
    }
}


//std::vector<Triangle> loadGLTFMesh(const std::string& filename) {
//    tinygltf::Model model;
//    tinygltf::TinyGLTF loader;
//    std::string err, warn;
//
//    bool ret;
//    if (filename.rfind(".glb") != std::string::npos) {
//        ret = loader.LoadBinaryFromFile(&model, &err, &warn, filename); // GLB
//    }
//    else {
//        ret = loader.LoadASCIIFromFile(&model, &err, &warn, filename); // glTF
//    }
//
//    if (!warn.empty()) std::cout << "Warn: " << warn << std::endl;
//    if (!err.empty())  std::cerr << "Err: " << err << std::endl;
//    if (!ret) throw std::runtime_error("Failed to load glTF file: " + filename);
//
//    Mesh mesh;
//    std::vector<Triangle> triangles;
//
//    // === Loop over all meshes ===
//    for (const auto& gltfMesh : model.meshes) {
//        // Each mesh can have multiple primitives
//        for (const auto& primitive : gltfMesh.primitives) {
//            Mesh mesh;
//
//            // ===== Indices =====
//            {
//                const tinygltf::Accessor& accessor = model.accessors[primitive.indices];
//                const tinygltf::BufferView& view = model.bufferViews[accessor.bufferView];
//                const tinygltf::Buffer& buffer = model.buffers[view.buffer];
//
//                const void* dataPtr = buffer.data.data() + view.byteOffset + accessor.byteOffset;
//                size_t indexCount = accessor.count;
//
//                if (accessor.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT) {
//                    const uint16_t* buf = static_cast<const uint16_t*>(dataPtr);
//                    for (size_t i = 0; i < indexCount; i++) {
//                        mesh.indices.push_back(static_cast<uint32_t>(buf[i]));
//                    }
//                }
//                else if (accessor.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT) {
//                    const uint32_t* buf = static_cast<const uint32_t*>(dataPtr);
//                    for (size_t i = 0; i < indexCount; i++) {
//                        mesh.indices.push_back(buf[i]);
//                    }
//                }
//            }
//
//            // ===== Attributes =====
//            size_t vertexCount = model.accessors[primitive.attributes.find("POSITION")->second].count;
//            mesh.vertices.resize(vertexCount);
//
//            auto readAttribute = [&](const std::string& name, auto setter) {
//                auto it = primitive.attributes.find(name);
//                if (it == primitive.attributes.end()) return;
//
//                const tinygltf::Accessor& accessor = model.accessors[it->second];
//                const tinygltf::BufferView& view = model.bufferViews[accessor.bufferView];
//                const tinygltf::Buffer& buffer = model.buffers[view.buffer];
//
//                const unsigned char* dataPtr = buffer.data.data() + view.byteOffset + accessor.byteOffset;
//                size_t stride = accessor.ByteStride(view);
//
//                for (size_t i = 0; i < accessor.count; i++) {
//                    const float* v = reinterpret_cast<const float*>(dataPtr + stride * i);
//                    setter(i, v);
//                }
//                };
//
//            // Position
//            readAttribute("POSITION", [&](size_t i, const float* v) {
//                mesh.vertices[i].position = glm::vec3(v[0], v[1], v[2]);
//                });
//
//            // Normal
//            readAttribute("NORMAL", [&](size_t i, const float* v) {
//                mesh.vertices[i].normal = glm::vec3(v[0], v[1], v[2]);
//                });
//
//            // Build triangles
//            for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
//                uint32_t i0 = mesh.indices[i];
//                uint32_t i1 = mesh.indices[i + 1];
//                uint32_t i2 = mesh.indices[i + 2];
//
//                const Vertex& v0 = mesh.vertices[i0];
//                const Vertex& v1 = mesh.vertices[i1];
//                const Vertex& v2 = mesh.vertices[i2];
//
//                Triangle tri;
//                tri.v0 = v0.position;
//                tri.v1 = v1.position;
//                tri.v2 = v2.position;
//                tri.n0 = v0.normal;
//                tri.n1 = v1.normal;
//                tri.n2 = v2.normal;
//
//                triangles.push_back(tri);
//            }
//        }
//    }
//
//    return triangles;
//}


std::vector<Triangle> Scene::loadGLTFMesh(const std::string& filename, int fallbackMaterialId)
{
    tinygltf::Model model;
    tinygltf::TinyGLTF loader;
    std::string err, warn;

    bool ret = (filename.rfind(".glb") != std::string::npos)
        ? loader.LoadBinaryFromFile(&model, &err, &warn, filename)
        : loader.LoadASCIIFromFile(&model, &err, &warn, filename);

    if (!warn.empty()) std::cout << "Warn: " << warn << std::endl;
    if (!err.empty())  std::cerr << "Err: " << err << std::endl;
    if (!ret) throw std::runtime_error("Failed to load glTF file: " + filename);

    // store textures in Scene for CUDA upload later and remember their indices
    std::vector<int> textureIndexMap(model.textures.size(), -1);
    for (size_t texIdx = 0; texIdx < model.textures.size(); ++texIdx)
    {
        const tinygltf::Texture& tex = model.textures[texIdx];
        int source = tex.source;
        if (source < 0 || source >= static_cast<int>(model.images.size()))
        {
            continue;
        }

        const tinygltf::Image& img = model.images[source];
        LoadedTexture loadedTex;
        loadedTex.width = img.width;
        loadedTex.height = img.height;
        loadedTex.comp = img.component;
        loadedTex.data = img.image;

        textureIndexMap[texIdx] = static_cast<int>(textures.size());
        textures.push_back(std::move(loadedTex));
    }

    // convert glTF materials to scene materials and remember mapping
    std::vector<int> materialIndexMap(model.materials.size(), -1);
    for (size_t matIdx = 0; matIdx < model.materials.size(); ++matIdx)
    {
        const tinygltf::Material& gltfMaterial = model.materials[matIdx];

        Material material{};
        material.color = glm::vec3(1.0f);
        material.specular.exponent = 0.0f;
        material.specular.color = glm::vec3(1.0f);
        material.hasReflective = 0.0f;
        material.hasRefractive = 0.0f;
        material.indexOfRefraction = 1.0f;
        material.emittance = 0.0f;
        material.roughness = 0.0f;
        material.textureID = 0;
        material.textureWidth = 0;
        material.textureHeight = 0;
        material.textureIndex = -1;

        const auto& pbr = gltfMaterial.pbrMetallicRoughness;
        if (pbr.baseColorFactor.size() >= 3)
        {
            material.color = glm::vec3(
                static_cast<float>(pbr.baseColorFactor[0]),
                static_cast<float>(pbr.baseColorFactor[1]),
                static_cast<float>(pbr.baseColorFactor[2]));
        }

        if (pbr.baseColorTexture.index >= 0 &&
            pbr.baseColorTexture.index < static_cast<int>(textureIndexMap.size()))
        {
            int sceneTexIdx = textureIndexMap[pbr.baseColorTexture.index];
            if (sceneTexIdx >= 0 && sceneTexIdx < static_cast<int>(textures.size()))
            {
                material.textureIndex = sceneTexIdx;
                material.textureWidth = textures[sceneTexIdx].width;
                material.textureHeight = textures[sceneTexIdx].height;
            }
        }

        materialIndexMap[matIdx] = static_cast<int>(materials.size());
        materials.push_back(material);
    }

    std::vector<Triangle> triangles;

    for (const auto& gltfMesh : model.meshes)
    {
        for (const auto& primitive : gltfMesh.primitives)
        {
            Mesh mesh;
            // --- Indices ---
            {
                const tinygltf::Accessor& accessor = model.accessors[primitive.indices];
                const tinygltf::BufferView& view = model.bufferViews[accessor.bufferView];
                const tinygltf::Buffer& buffer = model.buffers[view.buffer];
                const unsigned char* base = buffer.data.data() + view.byteOffset + accessor.byteOffset;
                size_t count = accessor.count;

                switch (accessor.componentType)
                {
                case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(base);
                    for (size_t i = 0; i < count; i++) mesh.indices.push_back(p[i]);
                    break;
                }
                case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT: {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(base);
                    mesh.indices.insert(mesh.indices.end(), p, p + count);
                    break;
                }
                case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE: {
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(base);
                    for (size_t i = 0; i < count; i++) mesh.indices.push_back(p[i]);
                    break;
                }
                default:
                    throw std::runtime_error("Unsupported index type");
                }
            }

            // --- Vertex attributes ---
            auto posIt = primitive.attributes.find("POSITION");
            if (posIt == primitive.attributes.end()) continue;
            const tinygltf::Accessor& posAcc = model.accessors[posIt->second];
            mesh.vertices.resize(posAcc.count);

            auto read3 = [&](const std::string& name, auto setter)
                {
                    auto it = primitive.attributes.find(name);
                    if (it == primitive.attributes.end()) return;
                    const tinygltf::Accessor& acc = model.accessors[it->second];
                    const tinygltf::BufferView& view = model.bufferViews[acc.bufferView];
                    const tinygltf::Buffer& buffer = model.buffers[view.buffer];
                    const unsigned char* base = buffer.data.data() + view.byteOffset + acc.byteOffset;
                    size_t stride = acc.ByteStride(view);
                    for (size_t i = 0; i < acc.count; i++)
                    {
                        const float* v = reinterpret_cast<const float*>(base + i * stride);
                        setter(i, v);
                    }
                };

            auto read2 = [&](const std::string& name, auto setter)
                {
                    auto it = primitive.attributes.find(name);
                    if (it == primitive.attributes.end()) return;
                    const tinygltf::Accessor& acc = model.accessors[it->second];
                    const tinygltf::BufferView& view = model.bufferViews[acc.bufferView];
                    const tinygltf::Buffer& buffer = model.buffers[view.buffer];
                    const unsigned char* base = buffer.data.data() + view.byteOffset + acc.byteOffset;
                    size_t stride = acc.ByteStride(view);
                    for (size_t i = 0; i < acc.count; i++)
                    {
                        const float* v = reinterpret_cast<const float*>(base + i * stride);
                        setter(i, v);
                    }
                };

            // Position
            read3("POSITION", [&](size_t i, const float* v)
                { mesh.vertices[i].position = glm::vec3(v[0], v[1], v[2]); });

            // Normal
            read3("NORMAL", [&](size_t i, const float* v)
                { mesh.vertices[i].normal = glm::vec3(v[0], v[1], v[2]); });

            // Texcoords
            read2("TEXCOORD_0", [&](size_t i, const float* v)
                { mesh.vertices[i].uv = glm::vec2(v[0], v[1]); });

            // Build triangles
            for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3)
            {
                uint32_t i0 = mesh.indices[i];
                uint32_t i1 = mesh.indices[i + 1];
                uint32_t i2 = mesh.indices[i + 2];

                const Vertex& v0 = mesh.vertices[i0];
                const Vertex& v1 = mesh.vertices[i1];
                const Vertex& v2 = mesh.vertices[i2];

                Triangle tri;
                tri.v0 = v0.position; tri.v1 = v1.position; tri.v2 = v2.position;
                tri.n0 = v0.normal; tri.n1 = v1.normal; tri.n2 = v2.normal;
                tri.uv0 = v0.uv; tri.uv1 = v1.uv; tri.uv2 = v2.uv;
                tri.materialId = fallbackMaterialId;

                if (primitive.material >= 0 && primitive.material < static_cast<int>(materialIndexMap.size()))
                {
                    int sceneMaterialId = materialIndexMap[primitive.material];
                    if (sceneMaterialId >= 0)
                    {
                        tri.materialId = sceneMaterialId;
                    }
                }

                triangles.push_back(tri);
            }
        }
    }

    return triangles;
}

void Scene::loadFromJSON(const std::string& jsonName)
{
    std::ifstream f(jsonName);
    json data = json::parse(f);
    const auto& materialsData = data["Materials"];
    std::unordered_map<std::string, uint32_t> MatNameToID;
    for (const auto& item : materialsData.items())
    {
        const auto& name = item.key();
        const auto& p = item.value();
        Material newMaterial{};
        // TODO: handle materials loading differently
        if (p["TYPE"] == "Diffuse")
        {
            const auto& col = p["RGB"];
            newMaterial.color = glm::vec3(col[0], col[1], col[2]);
        }
        else if (p["TYPE"] == "Emitting")
        {
            const auto& col = p["RGB"];
            newMaterial.color = glm::vec3(col[0], col[1], col[2]);
            newMaterial.emittance = p["EMITTANCE"];
        }
        else if (p["TYPE"] == "Specular")
        {
            const auto& col = p["RGB"];
            newMaterial.color = glm::vec3(col[0], col[1], col[2]);
            newMaterial.specular.color = glm::vec3(col[0], col[1], col[2]);
            newMaterial.hasReflective = 1.f;
            auto roughIt = p.find("ROUGHNESS");
            if (roughIt != p.end()) newMaterial.roughness = roughIt->get<float>();
        }
        else if (p["TYPE"] == "Refractive") {
            const auto& col = p["RGB"];
            newMaterial.color = glm::vec3(col[0], col[1], col[2]);
            newMaterial.specular.color = glm::vec3(col[0], col[1], col[2]);
            newMaterial.hasRefractive = 1.f;
            auto roughIt = p.find("ROUGHNESS");
            if (roughIt != p.end()) newMaterial.roughness = roughIt->get<float>();
            auto IORIt = p.find("IOR");
            if (IORIt != p.end()) newMaterial.indexOfRefraction = IORIt->get<float>();
        }
        MatNameToID[name] = materials.size();
        materials.emplace_back(newMaterial);
    }
    const auto& objectsData = data["Objects"];
    for (const auto& p : objectsData)
    {
        const auto& type = p["TYPE"];
        Geom newGeom;
        if (type == "cube")
        {
            newGeom.type = CUBE;
        }
        else if (type == "sphere")
        {
            newGeom.type = SPHERE;
        }
        else
        {
            newGeom.type = MESH;
            auto It = p.find("MESHNAME");
            if (It != p.end()) {
                std::vector<Triangle> tris = loadGLTFMesh(It->get<std::string>(), MatNameToID[p["MATERIAL"]]);

                for (Triangle& tri : tris) {
                    if (tri.materialId < 0) {
                        tri.materialId = MatNameToID[p["MATERIAL"]];
                    }
                }


                int triStart = meshTriangles.size();
                meshTriangles.insert(meshTriangles.end(), tris.begin(), tris.end());
                int triEnd = meshTriangles.size();

                glm::vec3 boxMin(std::numeric_limits<float>::max());
                glm::vec3 boxMax(-std::numeric_limits<float>::max());
                for (const Triangle& tri : tris) {
                    const glm::vec3 triMin = glm::min(glm::min(tri.v0, tri.v1), tri.v2);
                    const glm::vec3 triMax = glm::max(glm::max(tri.v0, tri.v1), tri.v2);
                    boxMin = glm::min(boxMin, triMin);
                    boxMax = glm::max(boxMax, triMax);
                }

                newGeom.triStart = triStart;
                newGeom.triEnd = triEnd;
                newGeom.bboxMin = boxMin;
                newGeom.bboxMax = boxMax;
                newGeom.hasBoundingBox = !tris.empty();

#if USE_BVH
                if (!tris.empty()) {
                    int nodeStart = static_cast<int>(bvhNodes.size());
                    int triIdxStart = static_cast<int>(bvhTriIndices.size());
                    for (int idx = triStart; idx < triEnd; ++idx) {
                        bvhTriIndices.push_back(idx);
                    }
                    int rootIndex = buildMeshBVH(meshTriangles, bvhTriIndices, triIdxStart, triIdxStart + (triEnd - triStart), bvhNodes);
                    newGeom.bvhNodeStart = nodeStart;
                    newGeom.bvhNodeCount = static_cast<int>(bvhNodes.size()) - nodeStart;
                    newGeom.bvhRoot = rootIndex;
                    newGeom.bvhTriStart = triIdxStart;
                    newGeom.bvhTriCount = triEnd - triStart;
                }
#endif
            }
        }
        newGeom.materialid = MatNameToID[p["MATERIAL"]];
        const auto& trans = p["TRANS"];
        const auto& rotat = p["ROTAT"];
        const auto& scale = p["SCALE"];
        newGeom.translation = glm::vec3(trans[0], trans[1], trans[2]);
        newGeom.rotation = glm::vec3(rotat[0], rotat[1], rotat[2]);
        newGeom.scale = glm::vec3(scale[0], scale[1], scale[2]);
        newGeom.transform = utilityCore::buildTransformationMatrix(
            newGeom.translation, newGeom.rotation, newGeom.scale);
        newGeom.inverseTransform = glm::inverse(newGeom.transform);
        newGeom.invTranspose = glm::inverseTranspose(newGeom.transform);

        geoms.push_back(newGeom);
    }
    const auto& cameraData = data["Camera"];
    Camera& camera = state.camera;
    RenderState& state = this->state;
    camera.resolution.x = cameraData["RES"][0];
    camera.resolution.y = cameraData["RES"][1];
    float fovy = cameraData["FOVY"];
    state.iterations = cameraData["ITERATIONS"];
    state.traceDepth = cameraData["DEPTH"];
    state.imageName = cameraData["FILE"];
    const auto& pos = cameraData["EYE"];
    const auto& lookat = cameraData["LOOKAT"];
    const auto& up = cameraData["UP"];
    camera.position = glm::vec3(pos[0], pos[1], pos[2]);
    camera.lookAt = glm::vec3(lookat[0], lookat[1], lookat[2]);
    camera.up = glm::vec3(up[0], up[1], up[2]);

    //calculate fov based on resolution
    float yscaled = tan(fovy * (PI / 180));
    float xscaled = (yscaled * camera.resolution.x) / camera.resolution.y;
    float fovx = (atan(xscaled) * 180) / PI;
    camera.fov = glm::vec2(fovx, fovy);

    camera.right = glm::normalize(glm::cross(camera.view, camera.up));
    camera.pixelLength = glm::vec2(2 * xscaled / (float)camera.resolution.x,
        2 * yscaled / (float)camera.resolution.y);

    camera.view = glm::normalize(camera.lookAt - camera.position);

    //set up render camera stuff
    int arraylen = camera.resolution.x * camera.resolution.y;
    state.image.resize(arraylen);
    std::fill(state.image.begin(), state.image.end(), glm::vec3());
}
