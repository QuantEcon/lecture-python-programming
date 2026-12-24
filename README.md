# Python Programming for Economics and Finance

> [!IMPORTANT]
> **Published from [QuantEcon/lectures](https://github.com/QuantEcon/lectures) since 4 January 2027.** QuantEcon's lecture repository builds this series and makes each of its releases here, and this repository serves the site from those releases (see [Publishing](#publishing)), at https://python-programming.quantecon.org.
>
> **Where to send changes.** The lectures are edited in [QuantEcon/lectures](https://github.com/QuantEcon/lectures): please open a pull request that changes one there. Its [contributing guide](https://github.com/QuantEcon/lectures/blob/main/CONTRIBUTING.md#proposing-a-change-to-a-lecture) says how. The `lectures/` folder here is a copy that QuantEcon/lectures keeps up to date, and the series' translations are made from it. A pull request here that changes it is closed automatically. To report a problem with a lecture, open an issue here.

This website presents a set of lectures on Python programming for economics and finance.

## Jupyter notebooks

Jupyter notebook versions of each lecture are available for download
via the website.

## Publishing

Since the move, each release here is made by QuantEcon/lectures'
`publish.yml`, tagged `publish-YYYY-MM-DD`, and holds the built site;
the releases before it, up to `publish-2026dec07`, were built here.
[`deploy-release.yml`](.github/workflows/deploy-release.yml) deploys a
release to GitHub Pages and copies its notebooks to
[QuantEcon/lecture-python-programming.notebooks](https://github.com/QuantEcon/lecture-python-programming.notebooks).
To put an earlier release back, dispatch that workflow with the release's
tag:

```sh
gh workflow run deploy-release.yml --repo QuantEcon/lecture-python-programming -f tag=publish-YYYY-MM-DD
```

## Contributions

To comment on the lectures please add to or open an issue in the issue tracker (see above).

We welcome pull requests, in [QuantEcon/lectures](https://github.com/QuantEcon/lectures) (see the note at the top).

Please read the [QuantEcon style guide](https://manual.quantecon.org/intro.html) first, so that you can match our style.
