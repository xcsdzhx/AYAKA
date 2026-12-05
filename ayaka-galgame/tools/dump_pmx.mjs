// 解析 PMX，列出模型的 morph（表情）、骨骼、贴图、刚体信息
// 用法: node tools/dump_pmx.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { MMDParser } from '../vendor/three/examples/jsm/libs/mmdparser.module.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const pmxPath = path.resolve(
  here,
  '../../改模 神里 一测还原版（增加内测贴图替换版）_by_alutiya_788da0d0560efc73c7a0cab3bd0dab6e (1)/神里 内测还原/神里绫华.pmx'
);

const buf = fs.readFileSync(pmxPath);
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const pmx = new MMDParser.Parser().parsePmx(ab, true);

const morphTypes = ['group', 'vertex', 'bone', 'uv', 'uv1', 'uv2', 'uv3', 'uv4', 'material'];
const out = {
  model: { name: pmx.metadata.modelName, english: pmx.metadata.englishModelName, comment: pmx.metadata.comment },
  counts: {
    vertices: pmx.metadata.vertexCount,
    bones: pmx.metadata.boneCount,
    morphs: pmx.metadata.morphCount,
    rigidBodies: pmx.metadata.rigidBodyCount,
    constraints: pmx.metadata.constraintCount,
    materials: pmx.metadata.materialCount,
  },
  textures: pmx.textures,
  morphs: pmx.morphs.map((m, i) => ({ i, name: m.name, en: m.englishName, type: morphTypes[m.type] || m.type })),
  bones: pmx.bones.map((b, i) => ({ i, name: b.name, en: b.englishName })),
};

fs.writeFileSync(path.join(here, 'pmx_dump.json'), JSON.stringify(out, null, 2), 'utf8');

console.log('== model ==');
console.log(out.model.name, '/', out.model.english);
console.log('== counts ==', JSON.stringify(out.counts));
console.log('== textures ==');
for (const t of out.textures) {
  const p = path.resolve(path.dirname(pmxPath), t.replace(/\\/g, '/'));
  console.log((fs.existsSync(p) ? 'OK  ' : 'MISS') + '  ' + t);
}
console.log('== morphs ==');
for (const m of out.morphs) console.log(`${m.i}\t${m.type}\t${m.name}\t${m.en || ''}`);
console.log('== bones (关键) ==');
const keyBones = ['センター', 'グルーブ', '腰', '上半身', '上半身2', '首', '頭', '両目', '左目', '右目', '左腕', '右腕', '左ひじ', '右ひじ', '左手首', '右手首', '左肩', '右肩'];
for (const k of keyBones) {
  const b = out.bones.find((x) => x.name === k);
  console.log(`${b ? 'OK  ' : 'MISS'}  ${k}${b ? ' -> #' + b.i : ''}`);
}
console.log('== all bones ==');
console.log(out.bones.map((b) => b.name).join(' | '));
