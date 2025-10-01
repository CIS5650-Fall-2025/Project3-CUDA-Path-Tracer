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

using namespace std;
using json = nlohmann::json;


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


std::vector<Triangle> loadGLTFMesh(const std::string& filename) {
    tinygltf::Model model;
    tinygltf::TinyGLTF loader;
    std::string err, warn;

    bool ret;
    if (filename.rfind(".glb") != std::string::npos) {
        ret = loader.LoadBinaryFromFile(&model, &err, &warn, filename); // GLB
    }
    else {
        ret = loader.LoadASCIIFromFile(&model, &err, &warn, filename); // glTF
    }

    if (!warn.empty()) std::cout << "Warn: " << warn << std::endl;
    if (!err.empty())  std::cerr << "Err: " << err << std::endl;
    if (!ret) throw std::runtime_error("Failed to load glTF file: " + filename);

    Mesh mesh;
    std::vector<Triangle> triangles;

    // For simplicity: just take the first mesh & first primitive
    const tinygltf::Mesh& gltfMesh = model.meshes[0];
    const tinygltf::Primitive& primitive = gltfMesh.primitives[0];

    // ===== Indices =====
    {
        const tinygltf::Accessor& accessor = model.accessors[primitive.indices];
        const tinygltf::BufferView& view = model.bufferViews[accessor.bufferView];
        const tinygltf::Buffer& buffer = model.buffers[view.buffer];

        const void* dataPtr = buffer.data.data() + view.byteOffset + accessor.byteOffset;
        size_t indexCount = accessor.count;

        if (accessor.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT) {
            const uint16_t* buf = static_cast<const uint16_t*>(dataPtr);
            for (size_t i = 0; i < indexCount; i++) {
                mesh.indices.push_back(static_cast<uint32_t>(buf[i]));
            }
        }
        else if (accessor.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT) {
            const uint32_t* buf = static_cast<const uint32_t*>(dataPtr);
            for (size_t i = 0; i < indexCount; i++) {
                mesh.indices.push_back(buf[i]);
            }
        }
    }

    // ===== Attributes =====
    size_t vertexCount = model.accessors[primitive.attributes.find("POSITION")->second].count;
    mesh.vertices.resize(vertexCount);

    auto readAttribute = [&](const std::string& name, auto setter) {
        auto it = primitive.attributes.find(name);
        if (it == primitive.attributes.end()) return;

        const tinygltf::Accessor& accessor = model.accessors[it->second];
        const tinygltf::BufferView& view = model.bufferViews[accessor.bufferView];
        const tinygltf::Buffer& buffer = model.buffers[view.buffer];

        const unsigned char* dataPtr = buffer.data.data() + view.byteOffset + accessor.byteOffset;
        size_t stride = accessor.ByteStride(view);

        for (size_t i = 0; i < accessor.count; i++) {
            const float* v = reinterpret_cast<const float*>(dataPtr + stride * i);
            setter(i, v);
        }
        };

    // Position
    readAttribute("POSITION", [&](size_t i, const float* v) {
        mesh.vertices[i].position = glm::vec3(v[0], v[1], v[2]);
        });

    // Normal
    readAttribute("NORMAL", [&](size_t i, const float* v) {
        mesh.vertices[i].normal = glm::vec3(v[0], v[1], v[2]);
        });

    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        uint32_t i0 = mesh.indices[i];
        uint32_t i1 = mesh.indices[i + 1];
        uint32_t i2 = mesh.indices[i + 2];

        const Vertex& v0 = mesh.vertices[i0];
        const Vertex& v1 = mesh.vertices[i1];
        const Vertex& v2 = mesh.vertices[i2];

        Triangle tri;
        tri.v0 = v0.position;
        tri.v1 = v1.position;
        tri.v2 = v2.position;
        tri.n0 = v0.normal;
        tri.n1 = v1.normal;
        tri.n2 = v2.normal;

        triangles.push_back(tri);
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
                std::vector<Triangle> tris = loadGLTFMesh(It->get<std::string>());

                int triStart = meshTriangles.size();
                meshTriangles.insert(meshTriangles.end(), tris.begin(), tris.end());
                int triEnd = meshTriangles.size();

                glm::vec3 boxMin(std::numeric_limits<float>::max());
                glm::vec3 boxMax(std::numeric_limits<float>::min());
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
