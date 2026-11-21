import assert from "node:assert/strict";
import { GiB, gpuLimits, cacheBytes, hostLimit, optimizeMemory, arenaSettings } from "../ui/memory-plan.js";

const v = { mtp: "1", vision: "1", slots: "64", waves: "4", graphs: "16", split: "24", expert_preload_all: "1",
  expert_dram_mib: "0", ngram_dram_mib: "64", kv_dram_mib: "0", context: "32768", kv_pages: "512" };
const h = { gpus: 2, bounds: [0,24,48], slots: 64, ctx: 32768, kv_pages: 512,
  rows: Array.from({length:4},()=>({group:"steps"})), memory: { kind: "qfn", expert_bytes: 47 * GiB, ngram_bytes: 27 * GiB,
  devices: [0,1].map((d) => ({ name: `GPU ${d}`, pci: `0000:0${d+1}:00.0`, total: 24 * GiB, available: 22.5 * GiB })) } };
const sys = { ram_total: 128 * GiB, ram_used: 60 * GiB, proc_rss: 50 * GiB,
  gpus: [0,1].map((d) => ({ pci: `00000000:0${d+1}:00.0`, mem_used: 23 * GiB, display_active: d === 0 })) };
const spaces = [0,1].flatMap((device) => [
  { device, name: "experts", cap: 16 * GiB, parts: [] },
  { device, name: "state", cap: 4 * GiB, parts: [{label:"GDN recurrent state",bytes:3*GiB},{label:"KV cache: keys",bytes:GiB}] },
  { device, name: "VRAM", cap: 2 * GiB, parts: [{label:"dense weights",bytes:GiB},{label:"scratch",bytes:GiB}] }]);
for (const budgets of [[8,8],[8,16],[12,12],[8,24],[16,16],[12,24],[16,24],[20,24],[24,24]]) {
  const plan = optimizeMemory(v,h,budgets), limits = gpuLimits({...v,...plan},h,sys,spaces);
  const arenas = arenaSettings({...v,...plan},h,budgets,limits);
  assert.equal(+plan.kv_pages * 128, +plan.context * 2);
  assert(+plan.slots >= 16 && +plan.slots <= 64);
  assert(!("mtp" in plan) && !("expert_preload_all" in plan));
  assert.equal(plan.context, "32768", "Optimize preserves the selected context");
  assert(arenas.vram_limit_mib.split(",").every((n,d) => +n > 0 && +n < budgets[d]*1024));
}
assert.equal(optimizeMemory(v,h,[8,24]).split,"12");
assert.equal(optimizeMemory(v,h,[24,24]).split,"24");
const single = {...h,gpus:1,bounds:[0,48],memory:{...h.memory,devices:[h.memory.devices[1]]}};
const blocked = {...sys,gpus:[{pci:sys.gpus[0].pci,mem_used:24*GiB,display_active:true},{pci:sys.gpus[1].pci,mem_used:1*GiB,display_active:false}]};
const limits = gpuLimits(v,single,blocked,[]);
assert(limits[0].base < 3*1024,"CUDA/NVML mapping must use PCI identity");
assert(limits[0].min >= 2 && limits[0].max === 23, "an idle GPU offers its capacity less 512 MiB");
const safe = gpuLimits(v,h,sys,spaces);
for (let d=0;d<safe.length;d++) {
  const alloc = arenaSettings(v,h,safe.map(l=>l.min),safe).vram_limit_mib.split(',').map(Number);
  assert(alloc[d] >= safe[d].fixed+256, "minimum includes the fixed allocations");
  assert.equal(safe[d].max, 23, "a budget is the engine's own VRAM");
}
const reserve = arenaSettings(v,h,[22,24],safe).reserve_mib.split(',').map(Number);
assert.equal(reserve[0]-reserve[1],256,"no extra idle cushion on the secondary GPU");
const reversed = gpuLimits(v,h,{...sys,gpus:sys.gpus.map(g=>({...g,display_active:!g.display_active}))},spaces);
assert.deepEqual(reversed.map(l=>l.max),[23,23],"other apps, not the display, set the headroom");
const apps = gpuLimits(v,h,{...sys,gpus:sys.gpus.map(g=>({...g,mem_used:26*GiB}))},spaces);
assert.deepEqual(apps.map(l=>l.max),[20,20],"other apps' VRAM comes off the maximum");
const rounded = gpuLimits(v,{...h,memory:{...h.memory,devices:h.memory.devices.map(d=>({...d,total:d.total-524288}))}},
  {...sys,gpus:sys.gpus.map(g=>({...g,mem_total:24*GiB}))},spaces);
assert.equal(rounded[1].max,23,"use installed capacity, not CUDA's slightly smaller usable total");
const longer = gpuLimits({...v,context:"262144",kv_pages:"2048"},h,sys,spaces);
assert(longer.every((l,d)=>l.fixed>=safe[d].fixed+3*1024), "context growth includes KV buffers");
const occupied = gpuLimits(v,h,{...sys,gpus:sys.gpus.map((g)=>({...g,mem_used:24*GiB}))},[]);
assert(occupied.every((g)=>g.min>g.max),"busy GPUs must not offer impossible budgets");
assert.equal(hostLimit(v,h,{...sys,ram_total:16*GiB,ram_used:15*GiB,proc_rss:2*GiB}),0);
assert(hostLimit(v,h,sys) <= 106*GiB);
const dense = {...h,memory:{...h.memory,kind:"dense",expert_bytes:0,ngram_bytes:0}};
assert.equal(cacheBytes({...v,expert_dram_mib:"16384",expert_preload_all:"0"},dense),0);
const dp = optimizeMemory(v,dense,[24,24]);
assert.equal(dp.slots,"0");assert.equal(dp.split,"24");assert.equal(+dp.kv_pages*128,+dp.context*2);
assert.throws(()=>optimizeMemory(v,{...h,gpus:3},[24,24,24]),/one or two/);
console.log("Memory plans, budget bounds, device mapping and RAM limits passed.");
