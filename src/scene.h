#pragma once

#include "sceneStructs.h"

#include <vector>


class Scene
{
private:
    void loadFromJSON(const std::string& jsonName);
public:
    Scene(std::string filename);

    std::vector<Geom> geoms;
    std::vector<Material> materials;
    std::vector<Triangle> meshTriangles;
    std::vector<CpuTexture> meshTextures;
    std::vector<BvhNode> bvhNodes;
    std::vector<int> bvhTriIndices;
    RenderState state;

};
