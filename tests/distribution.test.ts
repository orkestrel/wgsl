import { cpSync } from 'node:fs'
import { join } from 'node:path'
import {
	// These exports remain available to proofs emitted by earlier scaffold releases.
	buildDistributionCases,
	createDistributionSuite,
	readDistributionManifestName,
	readDistributionOutput,
	runDistributionNode,
	writeDistributionFile,
} from './setupDistribution.js'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'

const DISTRIBUTION_SUITE = createDistributionSuite()

// Loads the installed package through its `import` entry, its `require` entry, and a physical copy
// at a second path, then has each copy's `isWGSLError` read every copy's errors.
const ERROR_DRIVER = `import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
const require = createRequire(import.meta.url)
const imported = await import(process.argv[2])
const required = require(process.argv[2])
const duplicate = process.argv[3]
const manifest = require(join(duplicate, 'package.json'))
const copied = await import(pathToFileURL(join(duplicate, manifest.exports['.'].import.default)).href)
const copies = [imported, required, copied]
assert.equal(new Set(copies.map((copy) => copy.WGSLError)).size, copies.length)
for (const source of copies) {
	for (const target of copies) {
		const error = new source.WGSLError('cross-copy', {
			code: 'VALIDATION',
			context: { cycle: ['first', 'second', 'first'] },
		})
		assert.equal(target.isWGSLError(error), true)
		assert.equal(error instanceof Error, true)
		assert.equal(error.name, 'WGSLError')
		assert.equal(error.code, 'VALIDATION')
		assert.deepEqual(error.context, { cycle: ['first', 'second', 'first'] })
		assert.equal(error[target.WGSL_ERROR_BRAND], error)
		class DetailedError extends source.WGSLError { name = 'DetailedError' }
		assert.equal(target.isWGSLError(new DetailedError('subclass', { code: 'ABORT' })), true)
		assert.equal(target.isWGSLError(Object.assign(new Error('look-alike'), { code: 'VALIDATION' })), false)
		assert.equal(target.isWGSLError(new Proxy(error, {})), false)
		const plain = {}
		Object.defineProperty(plain, target.WGSL_ERROR_BRAND, { value: plain })
		assert.equal(target.isWGSLError(plain), false)
		assert.equal(target.isWGSLError({ [source.WGSL_ERROR_BRAND]: true }), false)
	}
}
`

describe('installed package consumer', () => {
	const cases = buildDistributionCases(DISTRIBUTION_SUITE).map((row) => [row.label, row] as const)

	beforeAll(() => DISTRIBUTION_SUITE.start())

	afterAll(() => DISTRIBUTION_SUITE.destroy())

	it.for(cases)('proves the package %s', async ([, row], context) => {
		const observation = await row.observe(context)
		expect(observation.actual).toStrictEqual(observation.expected)
	})
	it('publishes no browser face this proof cannot drive [requires the registry]', (context) => {
		const faces = DISTRIBUTION_SUITE.read(context).entries.filter((entry) => entry.browsable)
		expect(faces.map((entry) => entry.subpath)).toStrictEqual([])
	})
	it('recognizes branded errors across formats and physical copies [requires the registry]', (context) => {
		const stage = DISTRIBUTION_SUITE.read(context)
		const name = readDistributionManifestName(join(stage.installed, 'package.json'))
		const duplicate = join(stage.consumer, 'duplicate')
		cpSync(stage.installed, duplicate, { recursive: true })
		const driver = join(stage.consumer, 'errors.mjs')
		writeDistributionFile(driver, ERROR_DRIVER)
		const result = runDistributionNode([driver, name, duplicate], stage.consumer)
		expect(readDistributionOutput(result)).toBe('')
		expect(result.status).toBe(0)
	})
})
