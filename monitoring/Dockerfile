# Grafana + Prometheus in one container for free hosting (Render).
# Prometheus scrapes the deployed app's public /metrics endpoint; Grafana is
# provisioned with this repo's dashboard and datasource.
FROM prom/prometheus:latest AS prom

FROM grafana/grafana:latest

USER root
COPY --from=prom /bin/prometheus /bin/prometheus
COPY monitoring/prometheus.yml.tmpl /etc/prometheus/prometheus.yml.tmpl
COPY monitoring/alerts.yml /etc/prometheus/alerts.yml
COPY monitoring/prometheus-datasource.yml /etc/grafana/provisioning/datasources/prometheus.yml
COPY monitoring/start.sh /start.sh
COPY grafana/provisioning/dashboards/dashboards.yml /etc/grafana/provisioning/dashboards/dashboards.yml
COPY grafana/dashboards /var/lib/grafana/dashboards

RUN chmod +x /start.sh && chown -R 472:472 /var/lib/grafana

ENV GF_AUTH_ANONYMOUS_ENABLED=true \
    GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer \
    GF_USERS_ALLOW_SIGN_UP=false \
    GF_ANALYTICS_REPORTING_ENABLED=false \
    GF_SECURITY_ADMIN_USER=admin

USER 472
EXPOSE 3000
ENTRYPOINT ["/start.sh"]
