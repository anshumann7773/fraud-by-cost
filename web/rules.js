// The same rules as fraud/decide.py. tests/web.test.js checks that both give the same bill.

/** The packed payments from fraud/export.py. Probabilities are kept as log-odds. */
export function unpack(buffer, { count, windows }) {
  const cents = new Uint32Array(buffer, 0, count), thousandths = new Int16Array(buffer, 4 * count, count);
  const fraud = new Uint8Array(buffer, 6 * count, count);
  const amount = Float64Array.from(cents, (c) => c / 100), raw = Float64Array.from(thousandths, (t) => t / 1000);
  const honest = new Float64Array(count);
  let at = 0;
  for (const { count: size, slope, shift } of windows) {
    for (const end = at + size; at < end; at++) honest[at] = raw[at] * slope + shift;
  }
  return { count, amount, fraud, raw, honest };
}

export const probability = (logOdds) => 1 / (1 + Math.exp(-logOdds));

/** Above these log-odds, a payment of this amount is blocked. */
export function border(rule, amount, { line, block, fee }) {
  if (rule === "nothing") return Infinity;
  return rule === "line" ? line : Math.log(block / (amount + fee));
}

export function bill(payments, score, rule, numbers) {
  const { count, amount, fraud } = payments, odds = payments[score];
  const sum = { frauds: 0, missed: 0, stolen: 0, handling: 0, stopped: 0, anger: 0, total: 0, nothing: 0, right: 0 };
  for (let n = 0; n < count; n++) {
    const blocked = odds[n] > border(rule, amount[n], numbers);
    if (fraud[n]) {
      sum.frauds++;
      sum.nothing += amount[n] + numbers.fee;
      if (!blocked) { sum.missed++; sum.stolen += amount[n]; }
    } else if (blocked) sum.stopped++;
  }
  sum.handling = sum.missed * numbers.fee;
  sum.anger = sum.stopped * numbers.block;
  sum.total = sum.stolen + sum.handling + sum.anger;
  sum.right = 1 - (sum.missed + sum.stopped) / count;
  return sum;
}
