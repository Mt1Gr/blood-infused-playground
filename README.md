# Blood-infused playground

Try [Blood](https://github.com/anomalyco/blood) by editing the greeting and its tests in [main.blood](main.blood). The package pins Blood 0.0.23 because the language is still pre-alpha.

Follow [Blood’s install instructions](https://github.com/anomalyco/blood#get-started) first. Native builds need Clang 16 or newer. From the repository root, run:

```sh
blood test
blood run                 # hello from playground
blood run -- "Ada Lovelace"  # hello, Ada Lovelace!
```

Run `blood test` after each experiment. For a full check and a standalone executable:

```sh
blood check
blood lint
blood build
./playground Ada
```

Use `blood guide` for syntax and `blood guide std` for standard library signatures. The [Blood skill](https://github.com/anomalyco/blood/blob/HEAD/skills/blood/SKILL.md) covers the workflow and common mistakes.
