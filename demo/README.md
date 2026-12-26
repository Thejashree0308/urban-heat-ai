# Urban Heat AI on Render

Choose a free Node web service, branch `render-demo`, root directory `demo`, build command `node --check app.js && node --check server.mjs`, start command `node server.mjs`, health path `/healthz`. No environment secrets or external packages are needed. Run locally with Node 24 and open http://localhost:10000.

This portfolio view uses rounded statistical summaries from the project and simplified public-domain [Natural Earth](https://www.naturalearthdata.com/) geography. The [source study](https://doi.org/10.5281/zenodo.19450931) is credited to Md Moniruzzaman. Run `python demo/export.py` from the rebuilt project root to refresh results. No raw records, live inference, model files or desktop QGIS project are served.
