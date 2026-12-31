import { StudioTile } from './Facts';
import Track from './Track';

// Well-known studios and channels, as TMDB names and draws them.
const LOGOS = 'https://image.tmdb.org/t/p/w300';
const STUDIOS = [
  { ref: 'company:420', name: 'Marvel Studios', logo: '/mIkZDuulwMPzESbzF9lg3rD8CcO.png', country: 'US' },
  { ref: 'network:213', name: 'Netflix', logo: '/wwemzKWzjKYJFfCeiB57q3r4Bcm.png', country: '' },
  { ref: 'company:3', name: 'Pixar', logo: '/1TjvGVDMYsj6JBxOAkUHpPEwLf7.png', country: 'US' },
  { ref: 'company:174', name: 'Warner Bros. Pictures', logo: '/zhD3hhtKB5qyv7ZeL4uLpNxgMVU.png', country: 'US' },
  { ref: 'company:2', name: 'Walt Disney Pictures', logo: '/wdrCwmRnLFJhEoH8GSfymY85KHT.png', country: 'US' },
  { ref: 'network:49', name: 'HBO', logo: '/tuomPhY2UtuPTqqFnKMVHvSb724.png', country: 'US' },
  { ref: 'company:33', name: 'Universal Pictures', logo: '/8lvHyhjr8oUKOOy2dKXoALWKdp0.png', country: 'US' },
  { ref: 'company:10342', name: 'Studio Ghibli', logo: '/uFuxPEZRUcBTEiYIxjHJq62Vr77.png', country: 'JP' },
  { ref: 'company:923', name: 'Legendary Pictures', logo: '/5UQsZrfbfG2dYJbx8DxfoTr2Bvu.png', country: 'US' },
  { ref: 'company:4', name: 'Paramount Pictures', logo: '/mMr8s78RBL5nzBzkvak9YtwjWQO.png', country: 'US' },
  { ref: 'company:521', name: 'DreamWorks Animation', logo: '/3BPX5VGBov8SDqTV7wC1L1xShAS.png', country: 'US' },
  { ref: 'company:5', name: 'Columbia Pictures', logo: '/71BqEFAF4V3qjjMPCpLuyJFB9A.png', country: 'US' },
  { ref: 'company:41077', name: 'A24', logo: '/1ZXsGaFPgrgS6ZZGS37AqD5uU12.png', country: 'US' },
  { ref: 'company:1', name: 'Lucasfilm Ltd.', logo: '/tlVSws0RvvtPBwViUyOFAO0vcQS.png', country: 'US' },
  { ref: 'network:2739', name: 'Disney+', logo: '/1edZOYAfoyZyZ3rklNSiUpXX30Q.png', country: '' },
  { ref: 'company:1632', name: 'Lionsgate', logo: '/cisLn1YAUuptXVBa0xjq7ST9cH0.png', country: 'US' },
].map(({ logo, ...studio }) => ({ ...studio, logo_url: `${LOGOS}${logo}` }));

export default function StudioRow({ onStudio, onAll }) {
  return (
    <section aria-label="Studios" className="defer">
      <Track title="Studios" count={STUDIOS.length} onAll={onAll}>
        {STUDIOS.map((studio) => <StudioTile key={studio.ref} studio={studio} onStudio={onStudio} className="h-[clamp(84px,8vw,124px)] w-[clamp(150px,15vw,236px)] px-6" />)}
      </Track>
    </section>
  );
}
