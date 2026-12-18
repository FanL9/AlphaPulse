# Front-end image: nginx serves the web page (HTML, CSS, JavaScript) and forwards /api to the back-end container,
# so the browser talks to one address and the back end is not published on the host. Built from this folder only.
FROM nginx:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html app.js trail.js ops.js backtest_report.js robust.js research_lab.js data_center.js factor_lab.js style.css /usr/share/nginx/html/

EXPOSE 80
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD wget -q -O /dev/null http://127.0.0.1/ || exit 1
