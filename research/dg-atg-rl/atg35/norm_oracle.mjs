// Offline ATG-35 oracle for FINAL packed, little-endian emitted values.
// Not a production/device certificate and not a direction-error check.
const formats = {
  f32: { bytes: 4, exponent: 8n, fraction: 23n, bias: 127 },
  bf16: { bytes: 2, exponent: 8n, fraction: 7n, bias: 127 },
  f64: { bytes: 8, exponent: 11n, fraction: 52n, bias: 1023 },
};

export function exactSquaredNorm(view, dtype, target = 128n) {
  const f = formats[dtype];
  if (!f || !(view instanceof DataView) || view.byteLength % f.bytes ||
      typeof target !== "bigint" || target < 0n) throw new TypeError("invalid input");
  const mask = (1n << f.exponent) - 1n;
  const frac = (1n << f.fraction) - 1n;
  const denominatorDepth = 2 * (f.bias + Number(f.fraction) - 1);
  const limit = target << BigInt(denominatorDepth);
  let units = 0n;
  for (let i = 0; i < view.byteLength; i += f.bytes) {
    const w = f.bytes === 8 ? view.getBigUint64(i, true) :
      BigInt(f.bytes === 4 ? view.getUint32(i, true) : view.getUint16(i, true));
    const exponent = (w >> f.fraction) & mask;
    if (exponent === mask) return { accepted: false, reason: "nonfinite", offset: i };
    const m = (w & frac) + (exponent === 0n ? 0n : 1n << f.fraction);
    const shift = exponent > 0n ? 2n * (exponent - 1n) : 0n;
    units += (m * m) << shift;
  }
  return { accepted: units <= limit, units, limit, unitExponent: -denominatorDepth };
}
