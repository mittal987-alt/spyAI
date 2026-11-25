# ===================================================================
# Multi-Stage Production Dockerfile for ModelAutopsy AI Frontend
# Stage 1: Build Vite / React TypeScript SPA
# Stage 2: Serve static bundle via hardened NGINX Alpine
# ===================================================================

# Stage 1: Builder
FROM node:20-alpine AS builder

WORKDIR /app

COPY package.json package-lock.json* ./
RUN npm install

COPY . .
RUN npm run build

# Stage 2: Runtime Web Server
FROM nginx:1.27-alpine AS runtime

COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD wget -qO- http://localhost/ || exit 1

CMD ["nginx", "-g", "daemon off;"]
