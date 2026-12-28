# syntax=docker/dockerfile:1
ARG NODE_IMAGE=node:26-bookworm-slim

##################################
# 1) BASE (deps + source)        #
##################################
FROM ${NODE_IMAGE} AS base
WORKDIR /app
RUN chown node:node /app

USER node

COPY --chown=node:node package*.json .npmrc ./
RUN --mount=type=secret,id=npmrc,target=/home/node/.npmrc,uid=1000,gid=1000,mode=0400,required=true npm ci

COPY --chown=node:node . .

##################################
# 2) DEV (hot-reload Nuxt)       #
##################################
FROM base AS dev
ENV NODE_ENV=development
RUN mkdir -p /app/.nuxt /app/node_modules/.cache /app/node_modules/.vite
EXPOSE 3000
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]

##################################
# 3) BUILD (Nuxt production)     #
##################################
FROM base AS build
ENV NODE_ENV=production
RUN npm run build

##################################
# 4) PROD (runtime minimal)      #
##################################
FROM ${NODE_IMAGE} AS prod
WORKDIR /app
ENV NODE_ENV=production
ENV HOST=0.0.0.0
ENV PORT=3000
ENV NITRO_HOST=0.0.0.0
ENV NITRO_PORT=3000

RUN chown node:node /app
COPY --from=build --chown=node:node /app/.output ./.output
COPY --from=build --chown=node:node /app/package*.json ./

USER node
EXPOSE 3000
CMD ["node", ".output/server/index.mjs"]
