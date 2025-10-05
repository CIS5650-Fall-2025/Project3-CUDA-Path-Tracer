#pragma once

#include "sceneStructs.h"


#include <vector>



class Scene
{
private:
    void loadFromJSON(const std::string& jsonName);
    std::vector<Triangle> loadGLTFMesh(const std::string& filename);
public:
    Scene(std::string filename);

    std::vector<Geom> geoms;
    std::vector<Material> materials;
    std::vector<Triangle> meshTriangles;
    std::vector<BvhNode> bvhNodes;
    std::vector<int> bvhTriIndices;
    RenderState state;
};
