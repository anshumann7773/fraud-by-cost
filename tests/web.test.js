// The page and the Python code must write the same bill.   node --test tests/web.test.js
import assert from "node:assert";
import { readFileSync } from "node:fs";
import test from "node:test";
import { bill, unpack } from "../web/rules.js";

const read = (name) => JSON.parse(readFileSync(new URL(`../${name}`, import.meta.url)));
const file = readFileSync(new URL("../web/payments.bin", import.meta.url));
const payments = unpack(new Uint8Array(file).buffer, read("web/payments.json"));
const costs = read("results/costs.json");
const numbers = { line: 0, block: costs.costs.block, fee: costs.costs.fee };

for (const [rule, score, name] of [["line", "raw", "score above 0.5"], ["amount", "raw", "by amount, raw score"], ["amount", "honest", "by amount, calibrated"]]) {
  test(name, () => {
    const expected = costs.rules.find((r) => r.model === "logistic, weighted" && r.rule === name);
    const { total, stopped, missed, frauds } = bill(payments, score, rule, numbers);
    // Scores are rounded to a thousandth in the file, so a payment right at the border may change sides.
    assert.ok(Math.abs(total - expected.cost) < 0.002 * expected.cost, `${total} and ${expected.cost}`);
    assert.ok(Math.abs(stopped - expected["good customers blocked"]) <= 20);
    assert.equal(frauds - missed, expected["frauds caught"]);
  });
}

test("blocking nothing", () => assert.equal(Math.round(bill(payments, "raw", "nothing", numbers).total), costs.nothing));
