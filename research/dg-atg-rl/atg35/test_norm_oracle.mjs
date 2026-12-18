import { exactSquaredNorm } from "./norm_oracle.mjs";
function assert(x, name) { if (!x) throw new Error(name); }
function packed(values, dtype) {
  const bytes = dtype === "f64" ? 8 : dtype === "bf16" ? 2 : 4;
  const out = new DataView(new ArrayBuffer(values.length * bytes));
  const tmp = new DataView(new ArrayBuffer(4));
  values.forEach((x, i) => {
    if (dtype === "f64") out.setFloat64(i * bytes, x, true);
    else if (dtype === "f32") out.setFloat32(i * bytes, x, true);
    else { tmp.setFloat32(0, x, true); out.setUint16(i * bytes, tmp.getUint32(0, true) >>> 16, true); }
  });
  return out;
}
let n = 0;
for (const dtype of ["f32", "bf16", "f64"]) {
  const ones = Array(128).fill(-1);
  const c = values => exactSquaredNorm(packed(values, dtype), dtype);
  const equal = c([...ones, -0]);
  assert(equal.accepted && equal.units === equal.limit, dtype + " equal");
  const tiny = 2 ** -27;
  const above = c([...ones, tiny]);
  assert(!above.accepted && above.units - above.limit === 1n << BigInt(-above.unitExponent - 54), dtype + " above");
  assert(128 + tiny * tiny === 128, "float summation rounds down");
  const below = c([...ones.slice(1), 1 - 2 ** -8, tiny]);
  assert(below.accepted && below.units < below.limit, dtype + " below");
  assert(c([...ones, Infinity]).reason === "nonfinite", dtype + " infinity");
  assert(c([...ones, NaN]).reason === "nonfinite", dtype + " NaN");
  const sub = dtype === "bf16" ? 2 ** -133 : dtype === "f32" ? 2 ** -149 : Number.MIN_VALUE;
  assert(c([sub]).units === 1n, dtype + " smallest subnormal");
  n += 6;
}
console.log(n + " exact norm controls passed");
